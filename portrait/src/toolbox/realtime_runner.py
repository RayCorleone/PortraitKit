import os
import cv2
import time
import torch
import numpy as np
import torch.nn as nn
import cv2; cv2.setNumThreads(0); cv2.ocl.setUseOpenCL(False)

from ..train.util import tensor_to_numpy, numpy_to_tensor
from ..train.util import construct_stitching_input, stitch_keypoints
from ..train.util import calculate_src_motion_dic, calculate_drv_motion_dic
from ..train.util import prepare_image, parse_output, prepare_paste_back, paste_back, paste_back_autofill
from ..utils.helper import is_image, dct2device
from ..utils.io import load_image_rgb, resize_to_limit

from .ort_model import ORTModel
from .inference import load_module_dic, compute_scale_from_borders, detect_black_borders


class RealtimeRunner:

    def __init__(self, cropper, config,
            use_fp16 = True,
            flag_paste_back = True,
        ):
        self.cropper = cropper
        self.module_dic = load_module_dic(config, use_fp16)
        self.stitching_input_size = self.get_stitching_input_size()

        self.src_path = None
        self.flag_paste_back = flag_paste_back
        if self.flag_paste_back:
            self.crop_mask = cv2.imread(config['crop_mask_path'], cv2.IMREAD_COLOR)

        device = 'cpu'
        for module in self.module_dic:   # 所有模型设置成eval
            self.module_dic[module].eval()
            device = next(self.module_dic[module].parameters()).device
        self.device = device
        self.use_fp16 = True if (device != 'cpu') and use_fp16 else False

        torch.backends.cudnn.benchmark = True
        self.autocast_ctx = (
            torch.amp.autocast(device_type='cuda', enabled=True, dtype=torch.float16) if self.use_fp16
            else torch.amp.autocast(device_type='cpu', enabled=False)
        )
        self.warmup()


    def get_stitching_input_size(self):
        size = None
        if 'S' not in self.module_dic:
            print("-NOTICE: module_dic does not contain 'S' key for stitching module.")
        else:
            first_linear = next(m for m in self.module_dic['S'].mlp if isinstance(m, nn.Linear))
            size = first_linear.in_features
        return size


    def warmup(self, logging=True):
        start = time.time()

        feature_3d = torch.randn(1, 32, 16, 64, 64).to(self.device).half()
        kp_source = torch.randn(1, 21, 3).to(self.device).half()
        kp_driving = torch.randn(1, 21, 3).to(self.device).half()
        source_image = torch.randn(1, 3, 256, 256).to(self.device).half()
        generator_input = torch.randn(1, 256, 64, 64).to(self.device).half()

        _ = self.module_dic['F'](source_image)
        _ = self.module_dic['M'](source_image)
        _ = self.module_dic['W'](feature_3d, kp_driving, kp_source)
        _ = self.module_dic['G'](generator_input)
        if self.stitching_input_size != None:
            stitching_input = torch.randn(1, self.stitching_input_size).to(self.device).half()
            _ = self.module_dic['S'](stitching_input)

        if logging:
            print(f"-NOTICE: Warmup completed in {time.time() - start:.2f} seconds.")


    def set_source_image(self, src_path):
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"!ERROR: Source image path {src_path} does not exist.")
        if not is_image(src_path):
            raise ValueError(f"!ERROR: Source image {src_path} is not a valid image file.")

        try:
            self.src_path = src_path
            with torch.inference_mode(), self.autocast_ctx:
                # 0.读入src_img和所有的drv_img
                src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
                self.src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)

                # 1.1 对src人脸剪裁256x256, 并保存好mask_c2o, 以便于之后恢复到原空间
                src_crop_dic = self.cropper.crop_image_with_align(self.src_img_ori, ret_mask_c2o=True)
                if src_crop_dic is None:
                    raise ValueError("Failed to crop source image. It may not contain a valid face.")
                src_img_256 = prepare_image(src_crop_dic['frame_crop'], self.device) #转化tensor并剪裁至 0~1
                self.src_mask_c2o = src_crop_dic['M_c2o']

                # 1.2 如果要粘贴回到原图空间, 要准备一下mask
                if self.flag_paste_back:
                    w, h = self.src_img_ori.shape[:2]
                    self.mask_ori_float = prepare_paste_back(self.crop_mask, self.src_mask_c2o, dsize=(h, w))

                # 2.提取一些source的数据, 因为这些数据会在生成时被反复利用
                src_motion_output = self.module_dic['M'](src_img_256)
                src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
                self.src_canonical_kps = src_motion_dic['canonical_kps']    #单独提取出来, 因为计算driving的隐式关键点需要用到它
                self.src_motion_dic = dct2device(src_motion_dic, self.device)
                self.src_feature = self.module_dic['F'](src_img_256)
            print(f"-NOTICE: Source image {src_path} processed successfully.")
            return True
        except Exception as e:
            print(f"!ERROR: Failed to process source image {src_path}. Error: {e}")
            return False


    def infer(self, drv_img, flag_autofill=True):
        if self.src_path is None:
            print("!ERROR: Source image not set. Please call set_source_image() first.")
            return np.zeros((512, 512, 3), dtype=np.uint8)

        with torch.inference_mode(), self.autocast_ctx:
            drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
            drv_img = np.array(drv_img, dtype='float32')
            drv_crop_dic = self.cropper.crop_image_without_align(drv_img, ret_mask_c2o=False)
            if drv_crop_dic is None:
                print("\r!ERROR: Failed to crop driving image. It may not contain a valid face.", end='')
                return np.zeros((512, 512, 3), dtype=np.uint8)
            drv_img_256 = prepare_image(drv_crop_dic['frame_crop'], self.device) #转化tensor并剪裁至 0~1

            drv_motion_output = self.module_dic['M'](drv_img_256)
            drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, self.src_canonical_kps)
            drv_motion_dic = dct2device(drv_motion_dic, self.device)

            if self.stitching_input_size != None:
                stitching_input = construct_stitching_input(self.src_motion_dic, drv_motion_dic, self.stitching_input_size)
                stitching_output = self.module_dic['S'](stitching_input)
                stitching_output = torch.nan_to_num(stitching_output, nan=0.0, posinf=0.0, neginf=0.0)
                drv_kepoints = stitch_keypoints(drv_motion_dic['keypoints'], stitching_output)
            else:
                drv_kepoints = drv_motion_dic['keypoints']

            warped_dic = self.module_dic['W'](self.src_feature, drv_kepoints, self.src_motion_dic['keypoints'])
            generated_512 = self.module_dic['G'](warped_dic['out'])     # B,256,64,64 -> B,3,512,512
            generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
            generated_512 = parse_output(generated_512)[0]

            # 不粘贴回到原图的话, 直接输出生成的512图像
            if not self.flag_paste_back:
                return generated_512
            # 粘贴回原图 + 需要autofill(即: 根据边缘黑框剪裁+自动补全剩余黑框)
            elif flag_autofill:
                borders = detect_black_borders(generated_512, threshold=8, frac_dark=0.6)
                scale = compute_scale_from_borders(borders, margin_px=2, s_min=1.0, s_max=1.25)
                generated_scaled = cv2.resize(generated_512, (int(256*scale), int(256*scale)), interpolation=cv2.INTER_LINEAR)
                start = (int(256*scale) - 256) // 2
                generated_256 = generated_scaled[start:start+256, start:start+256]
                pasted = paste_back_autofill(generated_256, self.src_mask_c2o, self.src_img_ori, self.mask_ori_float)
                return pasted
            # 粘贴回原图 + 不需要autofill(即: 直接缩放到256x256)
            else:
                generated_256 = cv2.resize(generated_512, (256, 256), interpolation=cv2.INTER_LINEAR)
                pasted = paste_back(generated_256, self.src_mask_c2o, self.src_img_ori, self.mask_ori_float)
                return pasted


class RealtimeRunnerOnnx:

    def __init__(self, cropper, config,
            flag_paste_back = True,
        ):
        self.device = config['device_id']
        self.cropper = cropper
        self.module_dic = self.load_onnx_module(config)
        self.stitching_input_size = config.get('stitching_input_size', None)

        self.src_path = None
        self.flag_paste_back = flag_paste_back
        if self.flag_paste_back:
            self.crop_mask = cv2.imread(config['crop_mask_path'], cv2.IMREAD_COLOR)
        self.warmup()


    def load_onnx_module(self, config):
        module_dic = {}
        ckpt_dir = config['ckpt_dir']
        module_dic['F'] = ORTModel(os.path.join(ckpt_dir, "appearance_feature_extractor.onnx"))
        module_dic['M'] = ORTModel(os.path.join(ckpt_dir, "motion_extractor.onnx"))
        module_dic['W'] = ORTModel(os.path.join(ckpt_dir, "warping_module.onnx"))
        module_dic['G'] = ORTModel(os.path.join(ckpt_dir, "spade_generator.onnx"))

        if config.get('stitching_input_size', None) != None:
            stitching_input_size = config['stitching_input_size']
            if stitching_input_size in [126, 128]:
                module_dic['S'] = ORTModel(os.path.join(ckpt_dir, f"stitching_module_{stitching_input_size}.onnx"))
            else:
                raise ValueError(f"!ERROR: stitching_input_size {stitching_input_size} is not supported, only 126 and 128 are available.")
        return module_dic


    def warmup(self, logging=True):
        start = time.time()

        feature_3d = np.random.random((1, 32, 16, 64, 64))
        kp_source = np.random.random((1, 21, 3))
        kp_driving = np.random.random((1, 21, 3))
        source_image = np.random.random((1, 3, 256, 256))
        generator_input = np.random.random((1, 256, 64, 64))

        _ = self.module_dic['F'].run({'input':source_image})
        _ = self.module_dic['M'].run({'input':source_image})
        _ = self.module_dic['W'].run({
            'src_feat': feature_3d,
            'drv_kps': kp_driving,
            'src_kps': kp_source,
        })
        _ = self.module_dic['G'].run({'input':generator_input})
        if self.stitching_input_size != None:
            stitching_input = np.random.random((1, self.stitching_input_size))
            _ = self.module_dic['S'].run({'input': stitching_input})

        if logging:
            print(f"-NOTICE: Warmup completed in {time.time() - start:.2f} seconds.")


    def set_source_image(self, src_path):
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"!ERROR: Source image path {src_path} does not exist.")
        if not is_image(src_path):
            raise ValueError(f"!ERROR: Source image {src_path} is not a valid image file.")

        try:
            self.src_path = src_path
            # 0.读入src_img和所有的drv_img
            src_img_ori = np.array(load_image_rgb(src_path), dtype='float32')
            self.src_img_ori = resize_to_limit(src_img_ori, max_dim=720, division=2)

            # 1.1 对src人脸剪裁256x256, 并保存好mask_c2o, 以便于之后恢复到原空间
            src_crop_dic = self.cropper.crop_image_with_align(self.src_img_ori, ret_mask_c2o=True)
            if src_crop_dic is None:
                raise ValueError("Failed to crop source image. It may not contain a valid face.")
            src_img_256 = prepare_image(src_crop_dic['frame_crop'], self.device, to_tensor=False)
            self.src_mask_c2o = src_crop_dic['M_c2o']

            # 1.2 如果要粘贴回到原图空间, 要准备一下mask
            if self.flag_paste_back:
                w, h = self.src_img_ori.shape[:2]
                self.mask_ori_float = prepare_paste_back(self.crop_mask, self.src_mask_c2o, dsize=(h, w))

            # 2.提取一些source的数据, 因为这些数据会在生成时被反复利用
            src_motion_output = self.module_dic['M'].run({"input": src_img_256})
            src_motion_output = numpy_to_tensor(src_motion_output, self.device)

            self.src_motion_dic = calculate_src_motion_dic(src_motion_output)
            self.src_canonical_kps = self.src_motion_dic['canonical_kps']    #单独提取出来, 因为计算driving的隐式关键点需要用到它
            self.src_feature = self.module_dic['F'].run({'input':src_img_256})['output']
            print(f"-NOTICE: Source image {src_path} processed successfully.")
            return True
        except Exception as e:
            print(f"!ERROR: Failed to process source image {src_path}. Error: {e}")
            return False


    def infer(self, drv_img, flag_autofill=True):
        if self.src_path is None:
            print("!ERROR: Source image not set. Please call set_source_image() first.")
            return np.zeros((512, 512, 3), dtype=np.uint8)

        drv_img = resize_to_limit(drv_img, max_dim=720, division=2)
        drv_img = np.array(drv_img, dtype='float32')
        drv_crop_dic = self.cropper.crop_image_without_align(drv_img, ret_mask_c2o=False)
        if drv_crop_dic is None:
            print("\r!ERROR: Failed to crop driving image. It may not contain a valid face.", end='')
            return np.zeros((512, 512, 3), dtype=np.uint8)
        drv_img_256 = prepare_image(drv_crop_dic['frame_crop'], self.device, to_tensor=False)

        drv_motion_output = self.module_dic['M'].run({'input': drv_img_256})
        drv_motion_output = numpy_to_tensor(drv_motion_output, self.device)
        drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, self.src_canonical_kps)

        if self.stitching_input_size != None:
            stitching_input = construct_stitching_input(self.src_motion_dic, drv_motion_dic, self.stitching_input_size)
            stitching_output = self.module_dic['S'].run({'input':tensor_to_numpy(stitching_input)})['output']
            stitching_output = np.nan_to_num(stitching_output, nan=0.0, posinf=0.0, neginf=0.0)
            drv_kepoints = stitch_keypoints(tensor_to_numpy(drv_motion_dic['keypoints']), stitching_output)
        else:
            drv_kepoints = tensor_to_numpy(drv_motion_dic['keypoints'])

        warped_dic = self.module_dic['W'].run({
            "src_feat": self.src_feature,
            "drv_kps": drv_kepoints,
            "src_kps": tensor_to_numpy(self.src_motion_dic['keypoints'])
        })
        generated_512 = self.module_dic['G'].run({'input':warped_dic['output']})['output']
        generated_512 = np.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)
        generated_512 = parse_output(generated_512)[0]

        # 不粘贴回到原图的话, 直接输出生成的512图像
        if not self.flag_paste_back:
            return generated_512
        # 粘贴回原图 + 需要autofill(即: 根据边缘黑框剪裁+自动补全剩余黑框)
        elif flag_autofill:
            borders = detect_black_borders(generated_512, threshold=8, frac_dark=0.6)
            scale = compute_scale_from_borders(borders, margin_px=2, s_min=1.0, s_max=1.25)
            generated_scaled = cv2.resize(generated_512, (int(256*scale), int(256*scale)), interpolation=cv2.INTER_LINEAR)
            start = (int(256*scale) - 256) // 2
            generated_256 = generated_scaled[start:start+256, start:start+256]
            pasted = paste_back_autofill(generated_256, self.src_mask_c2o, self.src_img_ori, self.mask_ori_float)
            return pasted
        # 粘贴回原图 + 不需要autofill(即: 直接缩放到256x256)
        else:
            generated_256 = cv2.resize(generated_512, (256, 256), interpolation=cv2.INTER_LINEAR)
            pasted = paste_back(generated_256, self.src_mask_c2o, self.src_img_ori, self.mask_ori_float)
            return pasted
