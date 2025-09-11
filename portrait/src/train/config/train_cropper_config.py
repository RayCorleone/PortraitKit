# coding: utf-8

from dataclasses import dataclass
from ...config.base_config import PrintableConfig, make_abs_path

@dataclass(repr=False)  # use repr from PrintableConfig
class TrainCropperConfig(PrintableConfig):
    # 检测器的设别要求
    device_id: int = 0              # [IN AC] gpu device id
    flag_force_cpu: bool = False    # [IN AC] force cpu inference, WIP

    # 初始化检测器
    insightface_root: str = make_abs_path("../../pretrained_weights/insightface")
    landmark_ckpt_path: str = make_abs_path("../../pretrained_weights/liveportrait/landmark.onnx")
    detection_thresh: float = 0.1   # [IN AC] detection threshold

    # Insightface Detection 参数
    face_sort_method: str = "large-small"   # 当出现多张脸时, InsightFace如何对人脸排序
    face_det_thresh: float = 0.25           # 提取的人脸的最小置信度

    # 依据landmark剪裁人脸的图像参数 (剪裁成256x256)
    dsize: int = 256                # [IN AC] crop size, 256x256
    scale: float = 2.3              # [IN AC] scale factor
    vx_ratio: float = 0             # [IN AC] vx ratio
    vy_ratio: float = -0.125        # [IN AC] vy ratio +up, -down
    flag_do_rot: bool = True        # [IN AC] whether to conduct the r
