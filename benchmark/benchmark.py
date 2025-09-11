import os
import cv2
import lpips
import torch
import numpy as np
from src.utils import resize_to_limit
from src.smirk_metric import SmirkMetric
from src.insightface_metric import InsightFaceMetric
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


loss_lpips = lpips.LPIPS(net='alex').cuda()   # net='alex' 使用 AlexNet 作为骨干网络 (默认和最常用的)
loss_insightface = InsightFaceMetric(0, './src/weights/insightface')
loss_smirk = SmirkMetric('cuda', './src/weights/smirk/SMIRK_em1.pt')


def prepare_img_for_lpips(img_rgb: np.ndarray) -> torch.Tensor:
    if img_rgb.shape != (256,256):
        img_rgb = cv2.resize(img_rgb, (256,256), interpolation=cv2.INTER_AREA)
    img_rgb = img_rgb * 2.0 - 1.0   # LPIPS 模型期望输入的图像张量是 [-1, 1] 范围的
    tens = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    return tens


def compute_frame_metrics(true_frame, pred_frame):
    """输入的 frame 的 pixel 值需要预处理到 0~1 之间, 建议也先resize_to_limit"""
    if true_frame.shape != pred_frame.shape:    # 确保输入两个图像的大小相同
        raise ValueError(f"!ERROR: true {true_frame.shape} and pred {pred_frame.shape} should be of the same shape.")
    true_frame = np.clip(true_frame, 0.0, 1.0, dtype=np.float32)    # 确保数值在 0~1 之间
    pred_frame = np.clip(pred_frame, 0.0, 1.0, dtype=np.float32)    # 确保数值在 0~1 之间

    # ---------------------------------------------------
    # Pixel L1: 像素的 L1 差距
    l1 = float(np.mean(np.abs(true_frame - pred_frame)))

    # ---------------------------------------------------
    # 将图像统一 resize 到 256x256, 以计算PSNR/SSIM
    true_frame_256 = cv2.resize(true_frame, (256,256), interpolation=cv2.INTER_AREA)
    pred_frame_256 = cv2.resize(pred_frame, (256,256), interpolation=cv2.INTER_AREA)
    # PSNR: Peak Signal-to-Noise Ratio
    psnr = float(peak_signal_noise_ratio(true_frame_256, pred_frame_256, data_range=1.0))
    # SSIM: Structural Similarity Index
    ssim = float(structural_similarity(true_frame_256, pred_frame_256, channel_axis=2, data_range=1.0))

    # ---------------------------------------------------
    # 准备tensor, 以计算LPIPS
    true_tensor_256 = prepare_img_for_lpips(true_frame_256)
    pred_tensor_256 = prepare_img_for_lpips(pred_frame_256)
    if torch.cuda.is_available():
        true_tensor_256 = true_tensor_256.cuda()
        pred_tensor_256 = pred_tensor_256.cuda()
    # LPIPS: Learned Perceptual Image Patch Similarity
    with torch.no_grad():
        lpips_alex = loss_lpips.forward(true_tensor_256, pred_tensor_256).cpu().item()

    # ---------------------------------------------------
    # CSIM 和 LMD: 人脸的余弦相似度, Landmark Mean Distances(average landmark distance)
    csim, lmd = loss_insightface.calculate_CSIM_and_LMD(true_frame, pred_frame)
    return {'L1': l1, 'PSNR': psnr, 'SSIM': ssim, 'LPIPS': lpips_alex, 'CSIM': csim, 'LMD': lmd}
    

def compute_frame_metrics_cross(true_src_frame, true_drv_frame, pred_frame):
    if true_src_frame.shape != pred_frame.shape:    # 确保输入两个图像的大小相同
        raise ValueError(f"!ERROR: true {true_src_frame.shape} and pred {pred_frame.shape} should be of the same shape.")
    true_src_frame = np.clip(true_src_frame, 0.0, 1.0, dtype=np.float32)    # 确保数值在 0~1 之间
    true_drv_frame = np.clip(true_drv_frame, 0.0, 1.0, dtype=np.float32)    # 确保数值在 0~1 之间
    pred_frame = np.clip(pred_frame, 0.0, 1.0, dtype=np.float32)    # 确保数值在 0~1 之间

    # 生成的图像应该和源图像有相似的面部特征
    csim = loss_insightface.calculate_CSIM(true_src_frame, pred_frame)

    # 生成的图像应该和驱动图像有相似的面部表情+姿态
    aed, apd = loss_smirk.calculate_AED_and_APD(true_drv_frame, pred_frame)
    return {'CSIM': csim, 'AED': aed, 'APD': apd}


def iterate_video_pairs(path_a, path_b, frame_step=10):
    """ 同时迭代两个视频，每隔 frame_step 帧返回一对帧。
    - 自动跳过首帧(index=0), 从 index=1 开始计数。
    - 当任一视频结束时停止。
    - 返回: (frame_index, frame_a_bgr, frame_b_bgr), BGR 为 cv2 默认格式。
    """
    cap_a = cv2.VideoCapture(path_a)
    cap_b = cv2.VideoCapture(path_b)
    if not cap_a.isOpened() or not cap_b.isOpened():
        raise RuntimeError("无法打开视频：{}, {}".format(path_a, path_b))

    frames_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
    if frames_a != frames_b:
        print(f"[WARNING] 视频帧数不一致: {path_a}({frames_a}帧) vs {path_b}({frames_b}帧)")

    try:
        ok_a, _ = cap_a.read()
        ok_b, _ = cap_b.read()
        if not ok_a or not ok_b:
            return  # 任一无法读取首帧则直接结束

        idx = 1  # 已经读取并丢弃了 index=0 的首帧
        while True:
            # 跳过中间帧：用 grab() 更快（只推进解码器不取出图像）
            for _ in range(frame_step - 1):
                ok_a = cap_a.grab()
                ok_b = cap_b.grab()
                if not ok_a or not ok_b:
                    return
                idx += 1

            # 取出要处理的这一帧
            ok_a, frame_a = cap_a.read()
            ok_b, frame_b = cap_b.read()
            if not ok_a or not ok_b:
                return

            idx += 1  # 当前取出的帧索引
            frame_a_rgb = cv2.cvtColor(frame_a, cv2.COLOR_BGR2RGB)
            frame_b_rgb = cv2.cvtColor(frame_b, cv2.COLOR_BGR2RGB)
            yield idx, frame_a_rgb, frame_b_rgb

    finally:
        cap_a.release()
        cap_b.release()


def get_result_for_same_id(
        frame_step = 3,
        true_dir = './data/driving',
        pred_dir = './data/generated/LivePortrait',
    ):
    per_video_means = {}   # {video_name: {metric: mean}}
    metrics_order = None
    n_videos = 0

    for true_name in os.listdir(true_dir):
        base_name = true_name.split('.')[0]
        pred_name = f"{base_name}-{base_name}.mp4"
        true_path = os.path.join(true_dir, true_name)
        pred_path = os.path.join(pred_dir, pred_name)
        if not os.path.exists(pred_path):
            print(f"!ERROR: result for {true_name} at {pred_path} not exist!")
            continue
        
        frame_sums = None
        frame_count = 0
        for idx, true_frame, pred_frame in iterate_video_pairs(true_path, pred_path, frame_step):
            # 处理 RGB 帧: 缩放到 0~1 之间, 同时限制最大尺度
            print(f"\rProcessing video [{true_name}|{pred_name}]'s {idx} frame...", end='')
            true_frame = resize_to_limit(true_frame, 720, 2) / 255.0
            pred_frame = resize_to_limit(pred_frame, 720, 2) / 255.0
            if true_frame.shape != pred_frame.shape:
                h, w, _ = pred_frame.shape
                true_frame = cv2.resize(true_frame, (w, h))

            # 计算各个指标
            metric_dict = compute_frame_metrics(true_frame, pred_frame)

            if metrics_order is None:
                metrics_order = list(metric_dict.keys())

            if frame_sums is None:
                frame_sums = {k: 0.0 for k in metric_dict.keys()}

            for k, v in metric_dict.items():
                frame_sums[k] += float(v)
            frame_count += 1

        if frame_count == 0:
            print(f"\n!WARN: no frames processed for {true_name}")
            continue

        # 视频内均值
        vid_means = {k: frame_sums[k] / frame_count for k in frame_sums.keys()}
        per_video_means[base_name] = vid_means
        n_videos += 1

    if n_videos == 0:
        print("\nNo videos processed. Check your directories and file names.")
        return {}, {}

    overall_means = {
        k: sum(per_video_means[vid][k] for vid in per_video_means.keys()) / n_videos
        for k in (metrics_order or next(iter(per_video_means.values())).keys())
    }

    return overall_means, per_video_means


def get_result_for_cross_id(
        frame_step = 3,
        true_drv_dir = './data/driving',
        true_src_dir = './data/source_cross',
        pred_dir = './data/generated_cross/LivePortrait',
    ):
    per_video_means = {}   # {video_name: {metric: mean}}
    metrics_order = None
    n_videos = 0

    for true_name in os.listdir(true_drv_dir):
        base_name = true_name.split('.')[0]
        pred_name = f"{base_name}-{base_name}.mp4"
        true_src_path = os.path.join(true_src_dir, f"{base_name}.jpg")
        true_drv_path = os.path.join(true_drv_dir, true_name)
        pred_path = os.path.join(pred_dir, pred_name)
        if not os.path.exists(pred_path):
            print(f"!ERROR: result for {true_name} at {pred_path} not exist!")
            continue
        if not os.path.exists(true_src_path):
            print(f"!ERROR: source for {true_name} at {true_src_path} not exist!")
            continue

        # 先加载一下true_src_frame
        true_src_frame = cv2.imread(true_src_path)
        true_src_frame = cv2.cvtColor(true_src_frame, cv2.COLOR_BGR2RGB)
        true_src_frame = resize_to_limit(true_src_frame, 720, 2) / 255.0

        frame_sums = None
        frame_count = 0
        for idx, true_drv_frame, pred_frame in iterate_video_pairs(true_drv_path, pred_path, frame_step):
            # 处理 RGB 帧: 缩放到 0~1 之间, 同时限制最大尺度
            print(f"\rProcessing video [{true_name}|{pred_name}]'s {idx} frame...", end='')
            true_drv_frame = resize_to_limit(true_drv_frame, 720, 2) / 255.0
            pred_frame = resize_to_limit(pred_frame, 720, 2) / 255.0
            if true_src_frame.shape != pred_frame.shape:
                h, w, _ = pred_frame.shape
                true_src_frame = cv2.resize(true_src_frame, (w, h))

            # 计算各个指标
            metric_dict = compute_frame_metrics_cross(true_src_frame, true_drv_frame, pred_frame)

            if metrics_order is None:
                metrics_order = list(metric_dict.keys())

            if frame_sums is None:
                frame_sums = {k: 0.0 for k in metric_dict.keys()}

            for k, v in metric_dict.items():
                frame_sums[k] += float(v)
            frame_count += 1

        if frame_count == 0:
            print(f"\n!WARN: no frames processed for {true_name}")
            continue

        # 视频内均值
        vid_means = {k: frame_sums[k] / frame_count for k in frame_sums.keys()}
        per_video_means[base_name] = vid_means
        n_videos += 1

    if n_videos == 0:
        print("\nNo videos processed. Check your directories and file names.")
        return {}, {}

    overall_means = {
        k: sum(per_video_means[vid][k] for vid in per_video_means.keys()) / n_videos
        for k in (metrics_order or next(iter(per_video_means.values())).keys())
    }

    return overall_means, per_video_means


if __name__ == "__main__":
    overall_means, _ = get_result_for_same_id(
        frame_step=3,
        true_dir='/path/to/true/driving',
        pred_dir='/path/to/pred/videos'
    )

    for k in overall_means.keys():
        print(f"{k}: {overall_means[k]:.4f}")

    overall_means, _ = get_result_for_cross_id(
        frame_step=3,
        true_drv_dir='/path/to/true/driving',
        true_src_dir='/path/to/true/source',
        pred_dir='/path/to/pred/videos'
    )

    for k in overall_means.keys():
        print(f"{k}: {overall_means[k]:.4f}")