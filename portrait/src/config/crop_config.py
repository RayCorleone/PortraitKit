# coding: utf-8

"""
parameters used for crop faces
"""

from dataclasses import dataclass

from .base_config import PrintableConfig, make_abs_path


@dataclass(repr=False)  # use repr from PrintableConfig
class CropConfig(PrintableConfig):
    insightface_root: str = make_abs_path("../../pretrained_weights/insightface")
    landmark_ckpt_path: str = make_abs_path("../../pretrained_weights/liveportrait/landmark.onnx")
    xpose_config_file_path: str = make_abs_path("../utils/dependencies/XPose/config_model/UniPose_SwinT.py")
    xpose_embedding_cache_path: str = make_abs_path('../utils/resources/clip_embedding')
    xpose_ckpt_path: str = make_abs_path("../../pretrained_weights/liveportrait_animals/xpose.pth")

    device_id: int = 0              # [IN AC] gpu device id
    flag_force_cpu: bool = False    # [IN AC] force cpu inference, WIP
    det_thresh: float = 0.1         # [IN AC] detection threshold

    ########## source image or video cropping option ##########
    scale: float = 2.3              # [IN AC] scale factor
    vx_ratio: float = 0             # [IN AC] vx ratio
    vy_ratio: float = -0.125        # [IN AC] vy ratio +up, -down
    flag_do_rot: bool = True        # [IN AC] whether to conduct the rotation when flag_do_crop is True
    dsize: int = 512                # crop size
    max_face_num: int = 0           # max face number, 0 mean no limit
    animal_face_type: str = "animal_face_9"  # animal_face_68 -> 68 landmark points, animal_face_9 -> 9 landmarks

    ########## driving video auto cropping option ##########
    scale_crop_driving_video: float = 2.2  # 2.0    # [IN AC] scale factor for cropping driving video
    vx_ratio_crop_driving_video: float = 0.0        # [IN AC] adjust y offset
    vy_ratio_crop_driving_video: float = -0.1       # [IN AC] adjust x offset
    direction: str = "large-small"                  # direction of cropping
