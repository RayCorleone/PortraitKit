import os
import cv2
import yaml
import torch
import numpy as np
import torch.nn as nn
import cv2; cv2.setNumThreads(0); cv2.ocl.setUseOpenCL(False)

from ..train.dataset import read_all_frames_rgb
from ..train.util import construct_stitching_input, stitch_keypoints
from ..train.util import load_model, calculate_src_motion_dic, calculate_drv_motion_dic
from ..train.util import prepare_image, parse_output, prepare_paste_back, paste_back, paste_back_autofill

from ..utils.video import images2video
from ..utils.io import load_image_rgb, resize_to_limit
from ..utils.helper import is_image, dct2device, basename


def detect_black_borders(
    img: np.ndarray,
    threshold: int = 8,
    frac_dark: float = 0.6
) -> dict:
    assert img.ndim == 3 and img.shape[2] == 3, "img 应为 HxWx3 BGR/RGB"
    H, W = img.shape[:2]
    gray = img.mean(axis=2)  # 简单均值灰度，uint8-safe

    def edge_width_along_axis(gray2d, axis=0):
        # axis=0: 从上/下扫行；axis=1: 从左/右扫列
        if axis == 0:
            lines = gray2d
        else:
            lines = gray2d.T  # 统一为“逐行”处理

        def scan_from_begin(lines):
            w = 0
            for row in lines:
                dark_ratio = (row < threshold).mean()
                if (row.mean() < threshold) or (dark_ratio > frac_dark):
                    w += 1
                else:
                    break
            return w

        def scan_from_end(lines):
            return scan_from_begin(lines[::-1])

        return scan_from_begin(lines), scan_from_end(lines)

    top, bottom = edge_width_along_axis(gray, axis=0)
    left, right = edge_width_along_axis(gray, axis=1)

    return {'left': left, 'right': right, 'top': top, 'bottom': bottom}


def compute_scale_from_borders(
    borders: dict,
    margin_px: int = 2,
    s_min: float = 1.0,
    s_max: float = 1.20
) -> float:
    need = max(borders.values()) + margin_px  # 取四边中最大的黑边
    need = float(max(0.0, need))              # 安全起见
    if need <= 0:
        return 1.0

    denom = 1.0 - (need / 256.0)
    if denom <= 0:
        s = s_max
    else:
        s = 1.0 / denom
        s = float(np.clip(s, s_min, s_max))
    return s


def center_crop(img: np.ndarray, size: int = 256) -> np.ndarray:
    H, W = img.shape[:2]
    y0 = max(0, (H - size) // 2)
    x0 = max(0, (W - size) // 2)
    return img[y0:y0+size, x0:x0+size].copy()


def load_module_dic(config, use_fp16=True):
    device = config['device_id']
    base_model_dir = os.path.join(config['ckpt_dir'], f"base_models_{config['base_version']}")
    model_configs = yaml.load(open(config['models_config'], 'r'), Loader=yaml.SafeLoader)

    ckpt_M = os.path.join(base_model_dir, 'motion_extractor.pth')
    ckpt_F = os.path.join(base_model_dir, 'appearance_feature_extractor.pth')
    ckpt_W = os.path.join(base_model_dir, 'warping_module.pth')
    ckpt_G = os.path.join(base_model_dir, 'spade_generator.pth')

    motion_extractor = load_model(ckpt_M, model_configs, device, 'motion_extractor')
    appearance_extractor = load_model(ckpt_F, model_configs, device, 'appearance_feature_extractor')
    warping_module = load_model(ckpt_W, model_configs, device, 'warping_module')
    spade_generator = load_model(ckpt_G, model_configs, device, 'spade_generator')
    module_dic = {'M': motion_extractor, 'F': appearance_extractor, 'W': warping_module, 'G': spade_generator,}

    if config.get('stitching_input_size', None) != None:
        stitching_model_dir = os.path.join(config['ckpt_dir'], f"stitching_models")
        stitching_input_size = config['stitching_input_size']
        chpt_S = os.path.join(stitching_model_dir, f'stitching_module_{stitching_input_size}.pth')
        if stitching_input_size in [126, 128]:
            stitching_module = load_model(chpt_S, model_configs, device, f'stitching_module_{stitching_input_size}')
        else:
            raise ValueError(f"!ERROR: stitching_input_size {stitching_input_size} is not supported, only 126 and 128 are available.")
        module_dic['S'] =  stitching_module

    if (device != 'cpu') and use_fp16:
        for module in module_dic:
            module_dic[module].half()
    return module_dic


def inference(
        cropper, module_dic,
        src_path_lst, drv_path_lst,
        save_dir,
        crop_mask_path,
        flag_paste_back=True,
        flag_autofill=True,
    ):
    """
     module_dic: 包含所有module的字典 {M, F, W, G}
     src_path_lst: N 条 src image 的路径
     drv_path_lst: N 条 drv video/image 的路径
    """
    if len(src_path_lst) != len(drv_path_lst):
        raise ValueError(f"!ERROR: source path {len(src_path_lst)} and driving path {len(drv_path_lst)} should be matched at size.")

    device = 'cpu'
    for module in module_dic:   # 所有模型设置成eval
        module_dic[module].eval()
        device = next(module_dic[module].parameters()).device
    use_fp16 = True if device != 'cpu' else False
    print(f'-NOTICE: inference running on {device} | dtype={"fp16" if use_fp16 else "fp32"}')

    if os.path.exists(save_dir) and os.path.isdir(save_dir):
        print(f'-NOTICE: generated video will be saved to {save_dir}')
    else:
        print(f"-NOTICE: creating saving dir {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
        print(f'-NOTICE: generated video will be saved to {save_dir}')

    if flag_autofill:
        paste_back_func = paste_back_autofill
    else:
        paste_back_func = paste_back

    torch.backends.cudnn.benchmark = True
    autocast_ctx = (
        torch.amp.autocast(device_type='cuda', enabled=True, dtype=torch.float16) if use_fp16
        else torch.amp.autocast(device_type='cpu', enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        if flag_paste_back:
            crop_mask = cv2.imread(crop_mask_path, cv2.IMREAD_COLOR)

        cnt = 0
        for src_path, drv_path in zip(src_path_lst, drv_path_lst):

            try:
                if not is_image(src_path):
                    print(f"!ERROR: source {src_path} is not an image, skipped this item.")
                    continue

                # 0.读入src_img和所有的drv_img
                src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
                src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)
                drv_lst = read_all_frames_rgb(drv_path)
                print(f"-NOTICE: [{cnt}] source image shape {src_img_ori.shape}")

                # 1.1 对src人脸剪裁256x256, 并保存好mask_c2o, 以便于之后恢复到原空间
                src_crop_dic = cropper.crop_image_with_align(src_img_ori, ret_mask_c2o=True)
                src_mask_c2o = src_crop_dic['M_c2o']
                src_img_256 = prepare_image(src_crop_dic['frame_crop'], device) #转化tensor并剪裁至 0~1

                # 1.2 如果要粘贴回到原图空间, 要准备一下mask
                if flag_paste_back:
                    w, h = src_img_ori.shape[:2]
                    mask_ori_float = prepare_paste_back(crop_mask, src_mask_c2o, dsize=(h, w))

                # 2.对drv人脸剪裁256x256
                for idx, drv_img in enumerate(drv_lst):
                    drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
                    drv_img = np.array(drv_img, dtype='float32')
                    drv_crop_dic = cropper.crop_image_without_align(drv_img, ret_mask_c2o=False)
                    # drv_crop_dic = cropper.crop_image_with_align(drv_img, ret_mask_c2o=False)
                    drv_img_256 = prepare_image(drv_crop_dic['frame_crop'], device) #转化tensor并剪裁至 0~1
                    drv_lst[idx] = drv_img_256
                print(f"-NOTICE: [{cnt}] driving video has {len(drv_lst)} frames")

                # 3.提取一些source的数据, 因为这些数据会在生成时被反复利用
                src_feature = module_dic['F'](src_img_256)
                src_motion_output = module_dic['M'](src_img_256)
                src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
                src_canonical_kps = src_motion_dic['canonical_kps']             #单独提取出来, 因为计算driving的隐式关键点需要用到它
                src_motion_dic = dct2device(src_motion_dic, device)

                # 4.循环drv_lst列表(存储着剪裁好的1x3x256x256图像), 逐帧处理
                generated_lst = []
                for drv_img_256 in drv_lst:
                    drv_motion_output = module_dic['M'](drv_img_256)
                    drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, src_canonical_kps) #转变成所需要的信息 (keypoints, rotation, delta, scale, translation)
                    drv_motion_dic = dct2device(drv_motion_dic, device)
                    warped_dic = module_dic['W'](src_feature, drv_motion_dic['keypoints'], src_motion_dic['keypoints'])
                    generated_512 = module_dic['G'](warped_dic['out'])     # B,256,64,64 -> B,3,512,512

                    generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
                    generated_512 = parse_output(generated_512)[0]

                    if not flag_paste_back: # 不粘贴回到原图的话, 保存生成的512图像
                        generated_lst.append(generated_512)
                    else:
                        borders = detect_black_borders(generated_512, threshold=8, frac_dark=0.6)
                        scale = compute_scale_from_borders(borders, margin_px=2, s_min=1.0, s_max=1.25)
                        generated_scaled = cv2.resize(generated_512, (int(256*scale), int(256*scale)), interpolation=cv2.INTER_LINEAR)
                        start = (int(256*scale) - 256) // 2
                        generated_256 = generated_scaled[start:start+256, start:start+256]

                        # generated_256 = cv2.resize(generated_512, (256, 256), interpolation=cv2.INTER_LINEAR)
                        pasted = paste_back_func(generated_256, src_mask_c2o, src_img_ori, mask_ori_float)
                        generated_lst.append(pasted)

                # 5.根据保存的列表, 输出视频文件到指定文件夹
                src_basename = basename(src_path)
                drv_basename = basename(drv_path)
                save_path = os.path.join(save_dir, f"{src_basename}-{drv_basename}.mp4")
                images2video(generated_lst, save_path)
                print(f'-NOTICE: [{cnt}] generated video saved to {save_path}')
                cnt += 1
            except Exception as e:
                print(f"-ERROR: {src_path} {drv_path} has error message: {e}")

    return cnt


def inference_with_stitching(
        cropper, module_dic,
        src_path_lst, drv_path_lst,
        save_dir,
        crop_mask_path,
        flag_paste_back=True,
        flag_autofill=True,
    ):
    """
     module_dic: 包含所有module的字典 {M, F, W, G, S}
     src_path_lst: N 条 src image 的路径
     drv_path_lst: N 条 drv video/image 的路径
    """
    if len(src_path_lst) != len(drv_path_lst):
        raise ValueError(f"!ERROR: source path {len(src_path_lst)} and driving path {len(drv_path_lst)} should be matched at size.")

    if 'S' not in module_dic:
        raise ValueError("!ERROR: module_dic should contain 'S' key for stitching module.")
    else:
        first_linear = next(m for m in module_dic['S'].mlp if isinstance(m, nn.Linear))
        stitching_input_size = first_linear.in_features
        print(f"-NOTICE: stitching input size is {stitching_input_size}")

    device = 'cpu'
    for module in module_dic:   # 所有模型设置成eval
        module_dic[module].eval()
        device = next(module_dic[module].parameters()).device
    use_fp16 = True if device != 'cpu' else False
    print(f'-NOTICE: inference running on {device} | dtype={"fp16" if use_fp16 else "fp32"}')

    if os.path.exists(save_dir) and os.path.isdir(save_dir):
        print(f'-NOTICE: generated video will be saved to {save_dir}')
    else:
        print(f"-NOTICE: creating saving dir {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
        print(f'-NOTICE: generated video will be saved to {save_dir}')

    if flag_autofill:
        paste_back_func = paste_back_autofill
    else:
        paste_back_func = paste_back

    torch.backends.cudnn.benchmark = True
    autocast_ctx = (
        torch.amp.autocast(device_type='cuda', enabled=True, dtype=torch.float16) if use_fp16
        else torch.amp.autocast(device_type='cpu', enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        if flag_paste_back:
            crop_mask = cv2.imread(crop_mask_path, cv2.IMREAD_COLOR)

        cnt = 0
        for src_path, drv_path in zip(src_path_lst, drv_path_lst):

            try:
                if not is_image(src_path):
                    print(f"!ERROR: source {src_path} is not an image, skipped this item.")
                    continue

                # 0.读入src_img和所有的drv_img
                src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
                src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)
                drv_lst = read_all_frames_rgb(drv_path)
                print(f"-NOTICE: [{cnt}] source image shape {src_img_ori.shape}")

                # 1.1 对src人脸剪裁256x256, 并保存好mask_c2o, 以便于之后恢复到原空间
                src_crop_dic = cropper.crop_image_with_align(src_img_ori, ret_mask_c2o=True)
                src_mask_c2o = src_crop_dic['M_c2o']
                src_img_256 = prepare_image(src_crop_dic['frame_crop'], device) #转化tensor并剪裁至 0~1

                # 1.2 如果要粘贴回到原图空间, 要准备一下mask
                if flag_paste_back:
                    w, h = src_img_ori.shape[:2]
                    mask_ori_float = prepare_paste_back(crop_mask, src_mask_c2o, dsize=(h, w))

                # 2.对drv人脸剪裁256x256
                for idx, drv_img in enumerate(drv_lst):
                    drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
                    drv_img = np.array(drv_img, dtype='float32')
                    drv_crop_dic = cropper.crop_image_without_align(drv_img, ret_mask_c2o=False)
                    drv_img_256 = prepare_image(drv_crop_dic['frame_crop'], device) #转化tensor并剪裁至 0~1
                    drv_lst[idx] = drv_img_256
                print(f"-NOTICE: [{cnt}] driving video has {len(drv_lst)} frames")

                # 3.提取一些source的数据, 因为这些数据会在生成时被反复利用
                src_feature = module_dic['F'](src_img_256)
                src_motion_output = module_dic['M'](src_img_256)
                src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
                src_canonical_kps = src_motion_dic['canonical_kps']             #单独提取出来, 因为计算driving的隐式关键点需要用到它
                src_motion_dic = dct2device(src_motion_dic, device)

                # 4.循环drv_lst列表(存储着剪裁好的1x3x256x256图像), 逐帧处理
                generated_lst = []
                for drv_img_256 in drv_lst:
                    drv_motion_output = module_dic['M'](drv_img_256)
                    drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, src_canonical_kps) #转变成所需要的信息 (keypoints, rotation, delta, scale, translation)
                    drv_motion_dic = dct2device(drv_motion_dic, device)

                    stitching_input = construct_stitching_input(src_motion_dic, drv_motion_dic, stitching_input_size)
                    stitching_output = module_dic['S'](stitching_input)
                    stitching_output = torch.nan_to_num(stitching_output, nan=0.0, posinf=0.0, neginf=0.0)
                    drv_kepoints = stitch_keypoints(drv_motion_dic['keypoints'], stitching_output)

                    warped_dic = module_dic['W'](src_feature, drv_kepoints, src_motion_dic['keypoints'])
                    generated_512 = module_dic['G'](warped_dic['out'])     # B,256,64,64 -> B,3,512,512
                    generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
                    generated_512 = parse_output(generated_512)[0]

                    if not flag_paste_back: # 不粘贴回到原图的话, 保存生成的512图像
                        generated_lst.append(generated_512)
                    else:
                        borders = detect_black_borders(generated_512, threshold=8, frac_dark=0.6)
                        scale = compute_scale_from_borders(borders, margin_px=2, s_min=1.0, s_max=1.25)
                        generated_scaled = cv2.resize(generated_512, (int(256*scale), int(256*scale)), interpolation=cv2.INTER_LINEAR)
                        start = (int(256*scale) - 256) // 2
                        generated_256 = generated_scaled[start:start+256, start:start+256]

                        # generated_256 = cv2.resize(generated_512, (256, 256), interpolation=cv2.INTER_LINEAR)
                        pasted = paste_back_func(generated_256, src_mask_c2o, src_img_ori, mask_ori_float)
                        generated_lst.append(pasted)

                # 5.根据保存的列表, 输出视频文件到指定文件夹
                src_basename = basename(src_path)
                drv_basename = basename(drv_path)
                save_path = os.path.join(save_dir, f"{src_basename}-{drv_basename}.mp4")
                images2video(generated_lst, save_path)
                print(f'-NOTICE: [{cnt}] generated video saved to {save_path}')
                cnt += 1
            except Exception as e:
                print(f"-ERROR: {src_path} {drv_path} has error message: {e}")

    return cnt


def direct_inference(module_dic, src_path_lst, drv_path_lst, save_dir):
    """
     module_dic: 包含所有module的字典 {M, F, W, G}
     src_path_lst: N 条 src image 的路径
     drv_path_lst: N 条 drv video/image 的路径
    """
    if len(src_path_lst) != len(drv_path_lst):
        raise ValueError(f"!ERROR: source path {len(src_path_lst)} and driving path {len(drv_path_lst)} should be matched at size.")

    device = 'cpu'
    for module in module_dic:   # 所有模型设置成eval
        module_dic[module].eval()
        device = next(module_dic[module].parameters()).device
    use_fp16 = True if device != 'cpu' else False
    print(f'-NOTICE: inference running on {device} | dtype={"fp16" if use_fp16 else "fp32"}')

    if os.path.exists(save_dir) and os.path.isdir(save_dir):
        print(f'-NOTICE: generated video will be saved to {save_dir}')
    else:
        print(f"-NOTICE: creating saving dir {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
        print(f'-NOTICE: generated video will be saved to {save_dir}')

    torch.backends.cudnn.benchmark = True
    autocast_ctx = (
        torch.amp.autocast(device_type='cuda', enabled=True, dtype=torch.float16) if use_fp16
        else torch.amp.autocast(device_type='cpu', enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        cnt = 0
        for src_path, drv_path in zip(src_path_lst, drv_path_lst):

            try:
                if not is_image(src_path):
                    print(f"!ERROR: source {src_path} is not an image, skipped this item.")
                    continue

                # 0.读入src_img和所有的drv_img
                src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
                src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)
                drv_lst = read_all_frames_rgb(drv_path)
                print(f"-NOTICE: [{cnt}] source image shape {src_img_ori.shape}")

                # 1.对src缩放到256x256
                src_img_256 = cv2.resize(src_img_ori, (256,256))
                src_img_256 = prepare_image(src_img_256, device) #转化tensor并剪裁至 0~1

                # 2.对drv人脸剪裁256x256
                for idx, drv_img in enumerate(drv_lst):
                    drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
                    drv_img = np.array(drv_img, dtype='float32')
                    drv_img_256 = cv2.resize(drv_img, (256,256))
                    drv_img_256 = prepare_image(drv_img_256, device) #转化tensor并剪裁至 0~1
                    drv_lst[idx] = drv_img_256
                print(f"-NOTICE: [{cnt}] driving video has {len(drv_lst)} frames")

                # 3.提取一些source的数据, 因为这些数据会在生成时被反复利用
                src_feature = module_dic['F'](src_img_256)
                src_motion_output = module_dic['M'](src_img_256)
                src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
                src_canonical_kps = src_motion_dic['canonical_kps']             #单独提取出来, 因为计算driving的隐式关键点需要用到它
                src_motion_dic = dct2device(src_motion_dic, device)

                # 4.循环drv_lst列表(存储着剪裁好的1x3x256x256图像), 逐帧处理
                generated_lst = []
                for drv_img_256 in drv_lst:
                    drv_motion_output = module_dic['M'](drv_img_256)
                    drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, src_canonical_kps) #转变成所需要的信息 (keypoints, rotation, delta, scale, translation)
                    drv_motion_dic = dct2device(drv_motion_dic, device)
                    warped_dic = module_dic['W'](src_feature, drv_motion_dic['keypoints'], src_motion_dic['keypoints'])
                    generated_512 = module_dic['G'](warped_dic['out'])     # B,256,64,64 -> B,3,512,512

                    generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
                    generated_512 = parse_output(generated_512)[0]

                    # 直接保存生成的512图像
                    generated_lst.append(generated_512)

                # 5.根据保存的列表, 输出视频文件到指定文件夹
                src_basename = basename(src_path)
                drv_basename = basename(drv_path)
                save_path = os.path.join(save_dir, f"{src_basename}-{drv_basename}.mp4")
                images2video(generated_lst, save_path)
                print(f'-NOTICE: [{cnt}] generated video saved to {save_path}')
                cnt += 1
            except Exception as e:
                print(f"-ERROR: {src_path} {drv_path} has error message: {e}")

    return cnt


def direct_inference_with_stitching(module_dic, src_path_lst, drv_path_lst, save_dir):
    """
     module_dic: 包含所有module的字典 {M, F, W, G, S}
     src_path_lst: N 条 src image 的路径
     drv_path_lst: N 条 drv video/image 的路径
    """
    if len(src_path_lst) != len(drv_path_lst):
        raise ValueError(f"!ERROR: source path {len(src_path_lst)} and driving path {len(drv_path_lst)} should be matched at size.")

    if 'S' not in module_dic:
        raise ValueError("!ERROR: module_dic should contain 'S' key for stitching module.")
    else:
        first_linear = next(m for m in module_dic['S'].mlp if isinstance(m, nn.Linear))
        stitching_input_size = first_linear.in_features
        print(f"-NOTICE: stitching input size is {stitching_input_size}")

    device = 'cpu'
    for module in module_dic:   # 所有模型设置成eval
        module_dic[module].eval()
        device = next(module_dic[module].parameters()).device
    use_fp16 = True if device != 'cpu' else False
    print(f'-NOTICE: inference running on {device} | dtype={"fp16" if use_fp16 else "fp32"}')

    if os.path.exists(save_dir) and os.path.isdir(save_dir):
        print(f'-NOTICE: generated video will be saved to {save_dir}')
    else:
        print(f"-NOTICE: creating saving dir {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
        print(f'-NOTICE: generated video will be saved to {save_dir}')

    torch.backends.cudnn.benchmark = True
    autocast_ctx = (
        torch.amp.autocast(device_type='cuda', enabled=True, dtype=torch.float16) if use_fp16
        else torch.amp.autocast(device_type='cpu', enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        cnt = 0
        for src_path, drv_path in zip(src_path_lst, drv_path_lst):

            try:
                if not is_image(src_path):
                    print(f"!ERROR: source {src_path} is not an image, skipped this item.")
                    continue

                # 0.读入src_img和所有的drv_img
                src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
                src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)
                drv_lst = read_all_frames_rgb(drv_path)
                print(f"-NOTICE: [{cnt}] source image shape {src_img_ori.shape}")

                # 1.对src缩放到256x256
                src_img_256 = cv2.resize(src_img_ori, (256,256))
                src_img_256 = prepare_image(src_img_256, device) #转化tensor并剪裁至 0~1

                # 2.对drv人脸剪裁256x256
                for idx, drv_img in enumerate(drv_lst):
                    drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
                    drv_img = np.array(drv_img, dtype='float32')
                    drv_img_256 = cv2.resize(drv_img, (256,256))
                    drv_img_256 = prepare_image(drv_img_256, device) #转化tensor并剪裁至 0~1
                    drv_lst[idx] = drv_img_256
                print(f"-NOTICE: [{cnt}] driving video has {len(drv_lst)} frames")

                # 3.提取一些source的数据, 因为这些数据会在生成时被反复利用
                src_feature = module_dic['F'](src_img_256)
                src_motion_output = module_dic['M'](src_img_256)
                src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
                src_canonical_kps = src_motion_dic['canonical_kps']             #单独提取出来, 因为计算driving的隐式关键点需要用到它
                src_motion_dic = dct2device(src_motion_dic, device)

                # 4.循环drv_lst列表(存储着剪裁好的1x3x256x256图像), 逐帧处理
                generated_lst = []
                for drv_img_256 in drv_lst:
                    drv_motion_output = module_dic['M'](drv_img_256)
                    drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, src_canonical_kps) #转变成所需要的信息 (keypoints, rotation, delta, scale, translation)
                    drv_motion_dic = dct2device(drv_motion_dic, device)

                    stitching_input = construct_stitching_input(src_motion_dic, drv_motion_dic, stitching_input_size)
                    stitching_output = module_dic['S'](stitching_input)
                    stitching_output = torch.nan_to_num(stitching_output, nan=0.0, posinf=0.0, neginf=0.0)
                    drv_kepoints = stitch_keypoints(drv_motion_dic['keypoints'], stitching_output)

                    warped_dic = module_dic['W'](src_feature, drv_kepoints, src_motion_dic['keypoints'])
                    generated_512 = module_dic['G'](warped_dic['out'])     # B,256,64,64 -> B,3,512,512
                    generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
                    generated_512 = parse_output(generated_512)[0]

                    # 直接保存生成的512图像
                    generated_lst.append(generated_512)

                # 5.根据保存的列表, 输出视频文件到指定文件夹
                src_basename = basename(src_path)
                drv_basename = basename(drv_path)
                save_path = os.path.join(save_dir, f"{src_basename}-{drv_basename}.mp4")
                images2video(generated_lst, save_path)
                print(f'-NOTICE: [{cnt}] generated video saved to {save_path}')
                cnt += 1
            except Exception as e:
                print(f"-ERROR: {src_path} {drv_path} has error message: {e}")

    return cnt
