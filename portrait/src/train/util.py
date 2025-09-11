import os
import cv2
import torch
import smtplib
import numpy as np
from email.header import Header
import matplotlib.pyplot as plt
from datetime import datetime, date
import matplotlib.patches as patches
from email.mime.text import MIMEText
from torch.utils.data.dataloader import default_collate

from ..utils.helper import basename
from ..utils.camera import headpose_pred_to_degree, get_rotation_matrix
from ..modules.spade_generator import SPADEDecoder
from ..modules.warping_network import WarpingNetwork, WarpingNetworkWrapper
from ..modules.appearance_feature_extractor import AppearanceFeatureExtractor
from ..modules.motion_extractor import MotionExtractor, MotionExtractorWrapper
from ..modules.stitching_retargeting_network import StitchingRetargetingNetwork


def rgb2bgr(image):
    return image[...,::-1]


def cur_time(format="%Y/%m/%d %H:%M:%S"):
    return datetime.now().strftime(format)


def is_valid_array(x):
    return isinstance(x, np.ndarray) and x.size > 0


def safe_collate(batch):
    """ 1) 过滤掉为 None 的样本
        2) 如果过滤完空了，返回 None (上层再取下一批)
    """
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return default_collate(batch)


def normalize_landmarks(landmarks, H, W):
    # landmarks: [B, N, 2], 像素坐标 -> [-1,1]空间
    x = landmarks[..., 0] / (W - 1) * 2 - 1
    y = landmarks[..., 1] / (H - 1) * 2 - 1
    return torch.stack([x, y], dim=-1)


def denormalize_landmarks(landmarks_norm, H, W):
    # landmarks: [B, N, 2], [-1,1]空间 -> 像素坐标
    x = (landmarks_norm[..., 0] + 1) * (W - 1) / 2
    y = (landmarks_norm[..., 1] + 1) * (H - 1) / 2
    return torch.stack([x, y], dim=-1)


def prepare_image(img: np.ndarray, device, to_tensor=True):
    """ construct the input as standard
    img: HxWx3, uint8, 256x256
    """
    h, w = img.shape[:2]
    if h != 256 or w != 256:
        x = cv2.resize(img, (256,256))
    else:
        x = img.copy()

    if x.ndim == 3:
        x = x[np.newaxis].astype(np.float32) / 255.  # HxWx3 -> 1xHxWx3, normalized to 0~1
    elif x.ndim == 4:
        x = x.astype(np.float32) / 255.  # BxHxWx3, normalized to 0~1
    else:
        raise ValueError(f'img ndim should be 3 or 4: {x.ndim}')
    x = np.clip(x, 0, 1)  # clip to 0~1

    if not to_tensor:
        x = x.transpose(0, 3, 1, 2)  # BxHxWx3 -> Bx3xHxW
    else:
        x = torch.from_numpy(x).permute(0, 3, 1, 2)  # 1xHxWx3 -> 1x3xHxW
        x = x.to(device)
    return x


def parse_output(out: torch.Tensor) -> np.ndarray:
    """ construct the output as standard
    return: 1xHxWx3, uint8
    """
    if isinstance(out, torch.Tensor):
        out = out.data.cpu().numpy()
    out = np.transpose(out, [0,2,3,1])  # 1x3xHxW -> 1xHxWx3
    out = np.clip(out, 0, 1)  # clip to 0~1
    out = np.clip(out * 255, 0, 255).astype(np.uint8)  # 0~1 -> 0~255
    return out


def _transform_img(img, M, dsize, flags=cv2.INTER_LINEAR, borderMode=None):
    """ conduct similarity or affine transformation to the image, do not do border operation!
    img:
    M: 2x3 matrix or 3x3 matrix
    dsize: target shape (width, height)
    """
    if isinstance(dsize, tuple) or isinstance(dsize, list):
        _dsize = tuple(dsize)
    else:
        _dsize = (dsize, dsize)

    if borderMode is not None:
        return cv2.warpAffine(img, M[:2, :], dsize=_dsize, flags=flags, borderMode=borderMode, borderValue=(0, 0, 0))
    else:
        return cv2.warpAffine(img, M[:2, :], dsize=_dsize, flags=flags)


def prepare_paste_back(mask_crop, crop_M_c2o, dsize):
    """prepare mask for later image paste back
    """
    mask_ori = _transform_img(mask_crop, crop_M_c2o, dsize)
    mask_ori = mask_ori.astype(np.float32) / 255.
    return mask_ori


def paste_back(img_crop, M_c2o, img_ori, mask_ori):
    """paste back the image
    """
    dsize = (img_ori.shape[1], img_ori.shape[0])
    result = _transform_img(img_crop, M_c2o, dsize=dsize)
    result = np.clip(mask_ori * result + (1 - mask_ori) * img_ori, 0, 255).astype(np.uint8)
    return result


def paste_back_autofill(img_crop, M_c2o, img_ori, mask_ori, threshold=0):
    """paste back the image with autofill from original image
    """
    dsize = (img_ori.shape[1], img_ori.shape[0])
    result = _transform_img(img_crop, M_c2o, dsize=dsize)

    gray = np.mean(result, axis=-1)  # shape: (H, W) 转为灰度计算亮度
    dark_mask = gray <= threshold    # 找到暗于阈值的像素
    result[dark_mask] = img_ori[dark_mask]  # 用原图对应像素替换

    result = mask_ori * result + (1 - mask_ori) * img_ori   # 原有 mask 融合

    return np.clip(result, 0, 255).astype(np.uint8)


def calculate_drv_motion_dic(drv_motion_output, src_canonical_kps, keypoints_only=False):
    """对于driving而言, 需要从提取的结果字典+src的典范关键带中计算出有用的数据"""
    if drv_motion_output['kp'].shape[0] != src_canonical_kps.shape[0]:
        raise ValueError(f'ERROR: source and driving data should have the same batch size.')

    batch_size = drv_motion_output['kp'].shape[0]

    # 1.重塑提取的信息的形状
    delta = drv_motion_output['exp'].reshape(batch_size, -1, 3)            # 3d关键点的形变(BxNx3)
    pitch = headpose_pred_to_degree(drv_motion_output['pitch'])[:, None]   # 从预测66个bin->Bx1的pitch角度
    yaw = headpose_pred_to_degree(drv_motion_output['yaw'])[:, None]       # 从预测66个bin->Bx1的yaw角度
    roll = headpose_pred_to_degree(drv_motion_output['roll'])[:, None]     # 从预测66个bin->Bx1的roll角度
    scale = drv_motion_output['scale']         # 缩放系数(Bx1) (用于kp变换时, 添加一个维度成为Bx1x1)
    translation = drv_motion_output['t']    # 位移系数(Bx3) (用于kp变换时, 修改维度成为Bx1x3)

    # 2.总结提取头部姿态
    rotation = get_rotation_matrix(pitch, yaw, roll)    # 旋转矩阵(Bx3x3)
    if rotation.dtype != src_canonical_kps.dtype:
        rotation = rotation.to(dtype=src_canonical_kps.dtype)

    # 3.综合生成隐式关键点: scale * (R * canonical_kps, s + exp) + t
    keypoints = src_canonical_kps @ rotation + delta
    keypoints *= scale[..., None]  # (bs, num_kp, 3) * (bs, 1, 1) = (bs, k, 3)
    keypoints[:, :, 0:2] += translation[:, None, 0:2]    # remove z, only apply t_x t_y

    if keypoints_only:
        keypoints = torch.nan_to_num(keypoints, nan=0.0, posinf=0.0, neginf=0.0)
        return {'keypoints':keypoints}
    else:
        keypoints = torch.nan_to_num(keypoints, nan=0.0, posinf=0.0, neginf=0.0)
        rotation = torch.nan_to_num(rotation, nan=0.0, posinf=0.0, neginf=0.0)
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        scale = torch.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)
        translation = torch.nan_to_num(translation, nan=0.0, posinf=0.0, neginf=0.0)
        pitch = torch.nan_to_num(pitch, nan=0.0, posinf=0.0, neginf=0.0)
        yaw = torch.nan_to_num(yaw, nan=0.0, posinf=0.0, neginf=0.0)
        roll = torch.nan_to_num(roll, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            'keypoints':keypoints,          # 计算得到的3d隐式关键点 (BxNx3)

            'rotation':rotation,            # 计算得到的旋转矩阵 (Bx3x3)
            'delta':delta,                  # 原始提取的3d关键点形变 (BxNx3)
            'scale':scale,                  # 原始提取的尺度参数
            'translation':translation,      # 原始提取的位移参数
            'pitch':pitch, 'yaw':yaw, 'roll':roll,  # pitch, yaw, roll (in degree)
        }


def calculate_src_motion_dic(src_motion_output):
    """对于source而言, 可以从提取的结果字典中计算出有用的数据"""
    batch_size = src_motion_output['kp'].shape[0]

    # 1.重塑提取的信息的形状
    canonical_kps = src_motion_output['kp'].reshape(batch_size, -1, 3)     # 3d典范关键点(BxNx3)
    delta = src_motion_output['exp'].reshape(batch_size, -1, 3)            # 3d关键点的形变(BxNx3)
    pitch = headpose_pred_to_degree(src_motion_output['pitch'])[:, None]   # 从预测66个bin->Bx1的pitch角度
    yaw = headpose_pred_to_degree(src_motion_output['yaw'])[:, None]       # 从预测66个bin->Bx1的yaw角度
    roll = headpose_pred_to_degree(src_motion_output['roll'])[:, None]     # 从预测66个bin->Bx1的roll角度
    scale = src_motion_output['scale']         # 缩放系数(Bx1) (用于kp变换时, 添加一个维度成为Bx1x1)
    translation = src_motion_output['t']    # 位移系数(Bx3) (用于kp变换时, 修改维度成为Bx1x3)

    # 2.总结提取头部姿态
    rotation = get_rotation_matrix(pitch, yaw, roll)    # 旋转矩阵(Bx3x3)
    if rotation.dtype != canonical_kps.dtype:
        rotation = rotation.to(dtype=canonical_kps.dtype)

    # 3.综合生成隐式关键点: scale * (R * canonical_kps, s + exp) + t
    keypoints = canonical_kps @ rotation + delta
    keypoints *= scale[..., None]  # (bs, num_kp, 3) * (bs, 1, 1) = (bs, k, 3)
    keypoints[:, :, 0:2] += translation[:, None, 0:2]    # remove z, only apply t_x t_y

    keypoints = torch.nan_to_num(keypoints, nan=0.0, posinf=0.0, neginf=0.0)
    canonical_kps = torch.nan_to_num(canonical_kps, nan=0.0, posinf=0.0, neginf=0.0)
    rotation = torch.nan_to_num(rotation, nan=0.0, posinf=0.0, neginf=0.0)
    delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
    scale = torch.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)
    translation = torch.nan_to_num(translation, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        'keypoints':keypoints,          # 计算得到的3d隐式关键点 (BxNx3)
        'canonical_kps':canonical_kps,  # 原始提取的3d典范关键点 (BxNx3)

        'rotation':rotation,            # 计算得到的旋转矩阵 (Bx3x3)
        'delta':delta,                  # 原始提取的3d关键点形变 (BxNx3)
        'scale':scale,                  # 原始提取的尺度参数
        'translation':translation,      # 原始提取的位移参数
    }


def construct_stitching_input(src_motion_dic, drv_motion_dic, input_size):
    # src_kps(21*3) + drv_kps(21*3) + src_scale(1) + drv_scale(1)
    if input_size == 128:
        required_keys = ['keypoints', 'scale']
        for name, dic in [('src_motion_dic', src_motion_dic), ('drv_motion_dic', drv_motion_dic)]:
            for key in required_keys:
                if key not in dic:
                    raise KeyError(f"!ERROR: Missing key '{key}' in {name}.")

        # kps: [batch_size, 63]
        src_kps = src_motion_dic['keypoints'].reshape(src_motion_dic['keypoints'].shape[0], -1)
        drv_kps = drv_motion_dic['keypoints'].reshape(drv_motion_dic['keypoints'].shape[0], -1)

        # scale: [batch_size, 1]
        src_scale = src_motion_dic['scale']
        drv_scale = drv_motion_dic['scale']

        # [63 + 63 + 1 + 1 = 128]
        stitching_input = torch.cat([src_kps, drv_kps, src_scale, drv_scale], dim=1)
        return stitching_input

    # src_kps(21*3) + drv_kps(21*3)
    elif input_size == 126:
        required_keys = ['keypoints']
        for name, dic in [('src_motion_dic', src_motion_dic), ('drv_motion_dic', drv_motion_dic)]:
            for key in required_keys:
                if key not in dic:
                    raise KeyError(f"!ERROR: Missing key '{key}' in {name}.")

        # kps: [batch_size, 63]
        src_kps = src_motion_dic['keypoints'].reshape(src_motion_dic['keypoints'].shape[0], -1)
        drv_kps = drv_motion_dic['keypoints'].reshape(drv_motion_dic['keypoints'].shape[0], -1)

        # [63 + 63 = 126]
        stitching_input = torch.cat([src_kps, drv_kps], dim=1)
        return stitching_input

    else:
        raise ValueError(f"!ERROR: input size {input_size} is not recognized.")


def stitch_keypoints(keypoints, stitching_output):
    bs = keypoints.shape[0]
    num_kp = keypoints.shape[1]
    output_size = stitching_output.shape[1]

    # delta_kps(21x3) + tx,ty,tz(3) + scale(1)
    if output_size == 67:
        delta = stitching_output[...,:3*num_kp].reshape(bs, num_kp, 3)
        tx_ty_tz = stitching_output[...,3*num_kp:3*num_kp+3].reshape(bs, 1, 3)
        delta_scale = stitching_output[..., -1].reshape(bs, 1, 1)
        new_kps = (keypoints + delta + tx_ty_tz) * (1 + delta_scale*1e-1)
        return new_kps

    # delta_kps(21x3) + tx,ty(2)
    elif output_size == 65:
        delta = stitching_output[...,:3*num_kp].reshape(bs, num_kp, 3)
        tx_ty = stitching_output[...,3*num_kp:3*num_kp+2].reshape(bs, 1, 2)
        new_kps = keypoints + delta
        new_kps[...,:2] += tx_ty
        return new_kps

    # tx,ty(2)+ scale(1)
    elif output_size == 3:
        tx_ty = stitching_output[...,0:2].reshape(bs, 1, 2)
        delta_scale = stitching_output[...,-1].reshape(bs, 1, 1)
        new_kps = keypoints
        new_kps[...,:2] += tx_ty
        new_kps[...,:2] = new_kps[...,:2] * (1 + delta_scale*1e-1)
        return new_kps

    else:
        raise ValueError(f"!ERROR: output size {output_size} is not recognized.")


def load_model(ckpt_path, model_config, device, model_type):
    base_model_type = model_type.replace('_wrapper', '')
    model_params = model_config['model_params'][f'{base_model_type}_params']

    flag_use_wrapper = 'wrapper' in model_type
    if model_type == 'appearance_feature_extractor':
        model = AppearanceFeatureExtractor(**model_params).to(device)
    elif model_type == 'spade_generator':
        model = SPADEDecoder(**model_params).to(device)
    elif 'motion_extractor' in model_type:
        model = MotionExtractor(**model_params).to(device) if not flag_use_wrapper else MotionExtractorWrapper(**model_params).to(device)
    elif 'warping_module' in model_type:
        model = WarpingNetwork(**model_params).to(device) if not flag_use_wrapper else WarpingNetworkWrapper(**model_params).to(device)
    elif 'stitching_module' in model_type:
        model = StitchingRetargetingNetwork(**model_params).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 检查checkpoint_path是否存在, 然后决定是否加载模型
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=lambda storage, loc: storage))
    return model


def wing_loss(pred, target, w=2.0, eps=0.1, reduction="mean"):
    """ pred/target: (..., 2) 或任意形状，元素级 wing 损失
    论文原式:
        |x| < w : w * ln(1 + |x| / eps)
        else    : |x| - C,  C = w - w * ln(1 + w/eps)
    """
    pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)

    x = pred - target
    abs_x = torch.abs(x)
    C = w - w * torch.log(torch.tensor(1.0 + w / eps, device=pred.device))

    loss = torch.where(
        abs_x < w,
        w * torch.log1p(abs_x / eps),      # ln(1 + |x|/eps)
        abs_x - C
    )
    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    return loss


def create_face_mask_adaptive(
    lmk: torch.Tensor,
    image_size=(256, 256),
    top_ratio: float = 0.7,         # 额头向上扩张 = top_ratio * face_height
    side_extra_ratio: float = 0.25, # 左右额外扩张的比例（相对脸宽）
    neck_keep_ratio: float = 0.20,  # 下颌线向下保留颈部的比例（相对脸高）
) -> torch.Tensor:
    """
    根据人脸 landmarks 创建 (B,H,W) mask：
      - 上方：按比例相对人脸高度向上扩张，涵盖额头/部分发际；
      - 左右：按脸宽比例额外扩张；
      - 下方：根据 landmarks 估计下颌线，再按比例向下保留颈部。

    Args:
        landmarks: (B, 203, 2) 的 numpy 数组（像素坐标，未归一化）。
        image_size: (H, W)
        top_ratio: 额头向上扩张比例（相对脸高）。
        side_extra_ratio: 左右额外扩张比例（相对脸宽）。
        neck_keep_ratio: 颈部保留比例（相对脸高）。

    Returns:
        masks: (B, H, W) 的 tensor, 脸部区域为 1, 背景区域为 0
    """
    device = lmk.device
    B = lmk.shape[0]
    H, W = image_size
    landmarks = lmk.detach().cpu().numpy().astype(np.float32)

    masks = np.zeros((B, H, W), dtype=np.uint8)
    for i in range(B):
        pts = landmarks[i]
        finite = np.isfinite(pts).all(axis=1)   # 去掉 NaN/Inf
        pts = pts[finite]

        if pts.shape[0] < 3:
            continue

        # 基本 bbox
        x_min_all, y_min_all = pts.min(axis=0)
        x_max_all, y_max_all = pts.max(axis=0)
        face_h = max(10.0, y_max_all - y_min_all)
        face_w = max(10.0, x_max_all - x_min_all)

        # -------- 上：按比例扩张（额头/发际）--------
        up_px = top_ratio * face_h
        y_min = int(np.floor(y_min_all - up_px))

        # -------- 下：估计下颌线，再向下保留颈部 --------
        num_lower = max(5, int(0.10 * pts.shape[0]))
        # 取 y 最大的若干点（靠下），用中位数当下颌线
        lower_y = np.partition(pts[:, 1], -num_lower)[-num_lower:]
        jaw_y = float(np.median(lower_y))
        neck_px = neck_keep_ratio * face_h
        y_max = int(np.ceil(jaw_y + neck_px))

        # -------- 左右：在“耳朵外沿”基础上，额外再按脸宽比例扩张 --------
        extra_side = side_extra_ratio * face_w
        x_min = int(np.floor(x_min_all - extra_side))
        x_max = int(np.ceil (x_max_all + extra_side))

        # -------- 边界裁剪 --------
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(W, x_max), min(H, y_max)

        if x_min < x_max and y_min < y_max:
            masks[i, y_min:y_max, x_min:x_max] = 1

    return torch.from_numpy(masks).to(torch.uint8).to(device)


def get_benchmark_pairs(src_dir, drv_dir):
    if (not os.path.exists(src_dir)) or (not os.path.exists(drv_dir)):
        raise ValueError(f'{src_dir} or {drv_dir} not exist.')

    src_path_lst, drv_path_lst = [], []
    for src_file in os.listdir(src_dir):
        drv_file = f"{basename(src_file)}.mp4"
        src_path = os.path.join(src_dir, src_file)
        drv_path = os.path.join(drv_dir, drv_file)

        if not os.path.exists(drv_path):
            print(f'-ERROR: {src_file} does not have a matching mp4 drving file in {drv_file}')
            continue

        src_path_lst.append(src_path)
        drv_path_lst.append(drv_path)

    return src_path_lst, drv_path_lst


def tensor_to_numpy(data):
    def _to_numpy(t: torch.Tensor) -> np.ndarray:
        if t.device.type != "cpu":
            t = t.detach().to("cpu")
        if not t.is_contiguous():
            t = t.contiguous()
        return t.numpy()  # dtype 保持一致（float16 保留为 float16）

    if isinstance(data, torch.Tensor):
        return _to_numpy(data)
    elif isinstance(data, dict):
        return {k: _to_numpy(v) for k, v in data.items()}
    else:
        raise TypeError(f"Unsupported type {type(data)}; expected torch.Tensor or dict[str, torch.Tensor]")


def numpy_to_tensor(data, device: torch.device | str = "cpu", dtype: torch.dtype | None = None):
    def _to_tensor(a: np.ndarray) -> torch.Tensor:
        if not isinstance(a, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(a)}")
        # 确保 C 连续且可写，避免 from_numpy 的潜在限制
        if (not a.flags["C_CONTIGUOUS"]) or (not a.flags["WRITEABLE"]):
            a = np.ascontiguousarray(a.copy())
        t = torch.from_numpy(a)  # dtype 与 numpy 保持一致
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t.to(device)

    if isinstance(data, np.ndarray):
        return _to_tensor(data)
    elif isinstance(data, dict):
        return {k: _to_tensor(v) for k, v in data.items()}
    else:
        raise TypeError(f"Unsupported type {type(data)}; expected numpy.ndarray or dict[str, numpy.ndarray]")


# -----------------------------------------------------------------------------------------
# 可视化相关的函数
def show_image_with_bbox_and_lmk(
        image: np.ndarray,
        bbox: np.ndarray,
        box_color='red',
        linewidth=2,
        landmarks: np.ndarray = None,
        landmark_color='green',
        landmark_radius=2
    ):
    """显示图像, 绘制边界框和可选的landmarks点.

    参数:
        image (np.ndarray): 输入的RGB图像，形状为(H, W, 3)
        bbox (np.ndarray): 一个包含 [x1, y1, x2, y2] 的数组
        box_color (str): 框的颜色
        linewidth (int): 框线宽度
        landmarks (np.ndarray): 可选，一个形如 (N, 2) 的数组，表示 N 个点的 (x, y) 坐标
        landmark_color (str): 标记点的颜色
        landmark_radius (int): 标记点的半径（以像素为单位）
    """

    fig, ax = plt.subplots()
    ax.imshow(image)

    # 绘制 bbox
    if is_valid_array(bbox):
        assert bbox.shape == (4,), "bbox 必须是一个包含 4 个元素的数组 [x1, y1, x2, y2]"
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=linewidth,
            edgecolor=box_color,
            facecolor='none'
        )
        ax.add_patch(rect)

    # 如果有 landmarks，绘制点
    if landmarks is not None:
        assert landmarks.ndim == 2 and landmarks.shape[1] == 2, "landmarks 必须是 (N, 2) 形状的数组"
        for (x, y) in landmarks:
            circ = patches.Circle(
                (x, y),
                radius=landmark_radius,
                color=landmark_color
            )
            ax.add_patch(circ)

    plt.axis('off')
    plt.show()


def draw_crop_mask_on_original(original_img, crop_mask, M_c2o, color=(0, 255, 0), alpha=0.5):
    """
    将 crop 图像中的 mask 映射回原图坐标系，并绘制在原图上。

    参数:
        original_img: np.ndarray，原始图像 (H, W, 3)
        crop_mask: np.ndarray，crop图像中的二值mask (例如256x256)，值为0或1
        M_c2o: np.ndarray，3x3 仿射逆变换矩阵（crop → 原图）
        color: tuple，叠加颜色 (B, G, R)
        alpha: float，颜色透明度，0-1之间
    返回:
        result_img: 原图 + mask 叠加的可视化结果
    """
    h_orig, w_orig = original_img.shape[:2]
    h_crop, w_crop = crop_mask.shape[:2]

    # 将 mask warp 回原图坐标系
    mask_on_orig = cv2.warpAffine(
        (crop_mask * 255).astype(np.uint8), M_c2o[:2], (w_orig, h_orig),
        flags=cv2.INTER_NEAREST
    )

    # 创建彩色 mask
    color_mask = np.zeros_like(original_img)
    color_mask[mask_on_orig > 0] = color

    # 叠加可视化
    result_img = cv2.addWeighted(original_img, 1.0, color_mask, alpha, 0)

    fig, ax = plt.subplots()
    ax.imshow(result_img)
    return result_img


def show_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5):
    # 确保是 uint8
    img = (image.copy()*255).astype(np.uint8)
    mask = mask.astype(bool)

    # 生成彩色覆盖层
    overlay = np.zeros_like(img, dtype=np.uint8)
    overlay[mask] = color

    # 混合
    overlaid = img.copy()
    overlaid[mask] = ((1 - alpha) * img[mask] + alpha * overlay[mask]).astype(np.uint8)

    # 展示
    plt.figure(figsize=(6, 6))
    plt.imshow(overlaid)
    plt.axis("off")
    plt.show()


# -----------------------------------------------------------------------------------------
# helper to send email
def send_email(msg, subject='LivePortrait Update'):
    # get SMTP service
    smtp_server = 'smtp.gmail.com'
    smtp_port = 587
    sender_email = ""
    auth_code = ""
    receiver_email = ""

    # constract email message
    from_name  = 'Portrait - Update'
    to_name    = 'Myself'
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    body = f'{msg} \n (Timestamp: {now})'

    try:
        message = MIMEText(body, 'plain', 'utf-8')
        message['From'] = Header(from_name, 'utf-8')
        message['To'] =  Header(to_name, 'utf-8')
        message['Subject'] = Header(subject, 'utf-8')

        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, auth_code)
        server.sendmail(sender_email, [receiver_email], message.as_string())
        server.quit()

        print("-NOTICE: email delivered.")
    except Exception as e:
        print(f"-!ERROR: cannot send email {e}.")
