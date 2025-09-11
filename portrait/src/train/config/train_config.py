from typing import List
from dataclasses import dataclass, field
from ...config.base_config import PrintableConfig, make_abs_path


@dataclass(repr=False)  # use repr from PrintableConfig
class TrainConfig(PrintableConfig):

    load_ckpt: bool = True
    batch_size: int = 8     # fp16(2-10G; 6-18G; 8-22G)
    num_epochs: int = 20
    epoch_milestones: List[float] = field(default_factory=lambda: [10,])
    max_eval_cnt: int = 300     # 一个epoch最多验证N个数据
    max_train_cnt: int = -1     # 一个epoch最多训练N个数据
    ckpt_train_cnt: int = 500   # 一个epoch内每训练N个数据, 就保存一下checkpoint
    logging_train_cnt: int = 100   # 一个epoch内每训练N个数据, 就输出一下


    #--------------------------------------------------
    # Dataset related parameters
    random_seed: int = 43
    test_split: float = 0.001   # test size
    cross_id: bool = False      # True: 提供的srouce和driving不是同一个人
    align_ratio: float = 0.8    # 训练时有(1-align_ratio)的概率不对齐, 测试时都不对齐
    video_repeat_times: int = 10
    dataset_repeat_times: int = 1


    # ----------------------------------------------------
    device_id: int = 0
    gan_mode: str = 'hinge'     # 'hinge' or 'ls'
    models_config: str = make_abs_path('./models.yaml')  # portrait animation config
    perceptual_scales: List[float] = field(default_factory=lambda: [1])     # Image Pyramide相关参数
    transform_params: dict[str, float] = field(default_factory=lambda: {    # Equivariance Transformation相关参数
        "sigma_affine": 0.05, "sigma_tps": 0.005, "points_tps": 5 })
    wing_loss_w: float = 0.2    #(越大约惩罚小误差) 误差小于w, 逐渐收敛; 误差大于w, 类似L1
    wing_loss_eps: float = 0.05
    lmk_indexes: List[int] = field(default_factory=lambda: [6, 12, 18, 24, 30, 42, 90, 102, 48, 66])    # landmark(203) indexes for eyes(3+3) + lips(4)
    hopenet_snapshot: str = make_abs_path('../../pretrained_weights/hopenet/hopenet_robust_alpha1.pkl') # path to pretrained hopenet model
    insightface_root: str = make_abs_path('../../pretrained_weights/insightface')   # path for insightface


    # Stage1 generators - Checkpoints
    checkpoint_root: str = make_abs_path('../../checkpoints')   # root path for checkpoint
    checkpoint_F: str = make_abs_path(f'{checkpoint_root}/appearance_feature_extractor.pth')  # path to checkpoint of F
    checkpoint_M: str = make_abs_path(f'{checkpoint_root}/motion_extractor.pth')  # path to checkpoint pf M
    checkpoint_W: str = make_abs_path(f'{checkpoint_root}/warping_module.pth')  # path to checkpoint of W
    checkpoint_G: str = make_abs_path(f'{checkpoint_root}/spade_generator.pth')  # path to checkpoint of G

    # Stage1 discriminators - Checkpoints
    checkpoint_D_global: str = make_abs_path(f'{checkpoint_root}/discriminator_global.pth')


    # 声明各个模型是否为训练模式(控制norm层的更新) + 是否需要grad
    train_module_dic: dict[str, bool] = field(default_factory=lambda: {
        "M": True, "F": True, "W": True, "G": False,
        "VGG19": False, "Pyramid": False, "Hopenet": False,
    })

    # 各个损失的开关
    loss_dic: dict[str, bool] = field(default_factory=lambda: {
        "perceptual": True,     # Perceptual Loss (VGG19 and Image Pyramid)
        "deformation": True,    # Deformation Piror Loss (L1 Norm)
        "equivariance": True,   # Implicit Keypoints Equivariance Loss
        "headpose": True,       # Headpose Loss (Hopenet)
        "faceid": True,         # FaceID Loss (Cosine Similarity)
        "keypoint": True,       # Keypoint Piror Loss (Pairwise Distance + Average Depth)
        "lmk_guide": True,      # Landmark guided Wing Loss
        "gen_global": True,     # Global GANs Loss for Generators
        "gan_feature": False,   # Feature Matching Loss of Discriminators for Generators
        "disc_global": True,    # Global GANs Loss for Discriminators
    })


    # Generators 中各个损失的权重
    loss_weight_perceptual: List[float] = field(default_factory=lambda: [10,10,10,10,10])
    loss_weight_deformation: float = 5
    loss_weight_keypoint: float = 5
    loss_weight_equivariance: float = 20
    loss_weight_headpose: float = 2
    loss_weight_lmk_guide: float = 5
    loss_weight_faceid: float = 20
    loss_weight_gen_global: float = 1
    loss_weight_gan_feature: List[float] = field(default_factory=lambda: [3,3,3,3])

    # Discriminators 中各个损失的权重
    loss_weight_disc_global: float = 1

    # 各个模型的学习率
    lr_disc_global: float = 0.0002
    lr_motion_extractor: float = 0.00005
    lr_appearance_extractor: float = 0.00005
    lr_warping_module: float = 0.00005
    lr_spade_generator: float = 0.00005
