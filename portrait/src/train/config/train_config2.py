from typing import List
from dataclasses import dataclass, field
from ...config.base_config import PrintableConfig, make_abs_path


@dataclass(repr=False)  # use repr from PrintableConfig
class TrainConfig2(PrintableConfig):

    load_ckpt: bool = True
    batch_size: int = 12     # fp16(12-23G,)
    num_epochs: int = 300
    epoch_milestones: List[float] = field(default_factory=lambda: [20,50,100,150,200,250])
    max_eval_cnt: int = 400     # 一个epoch最多验证N个数据
    max_train_cnt: int = -1     # 一个epoch最多训练N个数据
    ckpt_train_cnt: int = 500   # 一个epoch内每训练N个数据, 就保存一下checkpoint
    logging_train_cnt: int = 100   # 一个epoch内每训练N个数据, 就输出一下


    #--------------------------------------------------
    # Dataset related parameters
    random_seed: int = 43
    test_split: float = 0.001   # test size
    cross_id: bool = True       # True: 提供的srouce和driving不是同一个人
    align_ratio: float = 0.5    # 训练时有(1-align_ratio)的概率不对齐, 测试时都不对齐
    video_repeat_times: int = 1
    dataset_repeat_times: int = 1


    # ----------------------------------------------------
    device_id: int = 0
    models_config: str = make_abs_path('./models.yaml')  # portrait animation config
    lmk_indexes: List[int] = field(default_factory=lambda: [6, 12, 18, 24, 30, 42, 90, 102, 48, 66])    # landmark(203) indexes for eyes(3+3) + lips(4)
    hopenet_snapshot: str = make_abs_path('../../pretrained_weights/hopenet/hopenet_robust_alpha1.pkl') # path to pretrained hopenet model
    insightface_root: str = make_abs_path('../../pretrained_weights/insightface')   # path for insightface


    # Stage2 generators - Checkpoints
    stitching_input_size: int = 128
    checkpoint_root: str = make_abs_path('../../checkpoints')   # root path for checkpoint
    checkpoint_F: str = make_abs_path(f'{checkpoint_root}/appearance_feature_extractor.pth')  # path to checkpoint of F
    checkpoint_M: str = make_abs_path(f'{checkpoint_root}/motion_extractor.pth')  # path to checkpoint pf M
    checkpoint_W: str = make_abs_path(f'{checkpoint_root}/warping_module.pth')  # path to checkpoint of W
    checkpoint_G: str = make_abs_path(f'{checkpoint_root}/spade_generator.pth')  # path to checkpoint of G
    checkpoint_S: str = make_abs_path(f'{checkpoint_root}/stitching_module_{stitching_input_size}.pth')  # path to checkpoint of S


    # 声明各个模型是否为训练模式(控制norm层的更新) + 是否需要grad
    train_module_dic: dict[str, bool] = field(default_factory=lambda: {
        "M": False, "F": False, "W": False, "G": False, "S": True,
    })

    # 各个损失的开关
    loss_dic: dict[str, bool] = field(default_factory=lambda: {
        "faceid": False,        # FaceID Loss (Cosine Similarity)
        "pixel_l1": True,       # Masked Pixel-wise L1 Loss
        "delta_prior": True,    # Prior Loss for Stitching Outputs (delta for kps)
    })

    # Stage2 训练中各个损失的权重
    loss_weight_faceid: float = 10
    loss_pixel_l1: float = 20
    loss_delta_prior: float = 10

    # 各个模型的学习率
    lr_motion_extractor: float = 0.00005
    lr_appearance_extractor: float = 0.00005
    lr_warping_module: float = 0.00005
    lr_spade_generator: float = 0.00005
    lr_stitching_module: float = 0.0005
