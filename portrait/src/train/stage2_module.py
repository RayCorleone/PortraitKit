import os
import yaml
import torch

from torch import nn
from datetime import datetime
from ..utils.helper import dct2device
from .modules.faceid_loss import InsightFaceIDLoss
from .util import load_model, calculate_src_motion_dic, calculate_drv_motion_dic
from .util import create_face_mask_adaptive, construct_stitching_input, stitch_keypoints


class Stage2Module(nn.Module):

    def __init__(self, configs=None):
        super(Stage2Module, self).__init__()

        self.configs = configs
        self.device_id = configs.device_id
        self.module_dic = {}    # 全部模块的字典
        self.model_configs = yaml.load(open(configs.models_config, 'r'), Loader=yaml.SafeLoader)
        self._init_generator_modules()  # Load 4 generator modules

        self.stitching_input_size = configs.stitching_input_size
        self._init_stitching_module()   # Load stitching module

        # Loss weights
        self.loss_weights = {
            "faceid": configs.loss_weight_faceid,
            "pixel_l1": configs.loss_pixel_l1,
            "delta_prior": configs.loss_delta_prior
        }

        # Loss module for face embedding loss (cosine similarity)
        if self.configs.loss_dic['faceid']:
            self.faceid_loss = InsightFaceIDLoss(
                device_id = self.device_id,
                insightface_root=configs.insightface_root,
                image_size=(512,512),
            )

        self._set_requires_grad()       # 批量设置各个含有params的模块的grad请求
        self.set_modules_mode('train')  # 预设值为train模式


    def _init_generator_modules(self):
        """ Initialize all of the generator modules in stage 1
         - motion_extractor -----M: Bx3x256x256 -> [4*(down+block)+全局平均池化] -> 768的向量 -> 多个任务头的结果字典
         - appearance_extractor -F: Bx3x256x256 -> [纯卷积] -> B,32,16,64,64
         - warping_module -------W: src_feature, drv_kps, src_kps -> 'occlusion_map', 'deformation', 'out'(Bx256x64x64)
         - spade_generator ------G: Bx256x64x64 -> Bx3x512x512
        """
        # 加载 M,F,W,G 这些主要的生成模型
        self.motion_extractor = load_model(self.configs.checkpoint_M, self.model_configs, self.device_id, 'motion_extractor')
        self.appearance_extractor = load_model(self.configs.checkpoint_F, self.model_configs, self.device_id, 'appearance_feature_extractor')
        self.warping_module = load_model(self.configs.checkpoint_W, self.model_configs, self.device_id, 'warping_module')
        self.spade_generator = load_model(self.configs.checkpoint_G, self.model_configs, self.device_id, 'spade_generator')

        # 添加这些模型到self.module_dic中
        self.module_dic['M'] = self.motion_extractor
        self.module_dic['F'] = self.appearance_extractor
        self.module_dic['W'] = self.warping_module
        self.module_dic['G'] = self.spade_generator
        print("-INIT: 4 generator modules initialized.")


    def _init_stitching_module(self):
        """加载stitching模型, 同时检查模型输入维度是否符合要求"""
        self.stitching_module = load_model(self.configs.checkpoint_S, self.model_configs, self.device_id, f'stitching_module_{self.stitching_input_size}')
        first_linear = next(m for m in self.stitching_module.mlp if isinstance(m, nn.Linear))
        if first_linear.in_features != self.stitching_input_size:
            raise ValueError(f"!ERROR: current stitching module has an input size of {first_linear.in_features} != {self.stitching_input_size}, please check {self.configs.models_config}.")
        self.module_dic['S'] = self.stitching_module
        print(f"-INIT: stitching module(s) initialized, input size is {self.stitching_input_size}.")


    def _set_requires_grad(self):
        """统一设置各个模块的参数是否需要记录梯度"""
        for module in self.module_dic:
            if self.configs.train_module_dic[module] == False:
                for param in self.module_dic[module].parameters():
                    param.requires_grad = False


    def save_generators(self, version=None):
        if version != None:
            folder = os.path.join(self.configs.checkpoint_root, f"ckpt2_{version}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            folder = os.path.join(self.configs.checkpoint_root, f'ckpt2_{timestamp}')
        os.makedirs(folder, exist_ok=True)

        torch.save(self.motion_extractor.state_dict(), os.path.join(folder, f"motion_extractor.pth"))
        torch.save(self.appearance_extractor.state_dict(), os.path.join(folder, f"appearance_feature_extractor.pth"))
        torch.save(self.warping_module.state_dict(), os.path.join(folder, f"warping_module.pth"))
        torch.save(self.spade_generator.state_dict(), os.path.join(folder, f"spade_generator.pth"))

        print(f'-SAVE: 4 generators saved in {folder} at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        return folder


    def save_stitching_module(self, version=None):
        if version != None:
            folder = os.path.join(self.configs.checkpoint_root, f"ckpt2_{version}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            folder = os.path.join(self.configs.checkpoint_root, f'ckpt2_{timestamp}')
        os.makedirs(folder, exist_ok=True)

        torch.save(self.stitching_module.state_dict(), os.path.join(folder, f"stitching_module_{self.stitching_input_size}.pth"))
        print(f'-SAVE: stitching module saved in {folder} at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        return folder


    def set_modules_mode(self, mode='train'):
        """自定义的train/eval函数, 控制各个模块的norm等层更新"""
        if mode == 'eval':
            self.eval()
        elif mode == 'train':
            for module in self.module_dic:
                if self.configs.train_module_dic[module] == True:
                    self.module_dic[module].train()
                else:
                    self.module_dic[module].eval()


    def forward(self, x):
        """
        Input:  x 包含"source"和"driving"两个0~1的图像数据(B,3,256,256)以及对应的lmk_203(B,203,2)
        Output: 各项Loss的字典 + 生成的图像(0~1之间的图像数据B,3,512,512)
        """
        # flag_aligned = x['flag_aligned']
        source = x['source'].to(self.device_id)
        driving = x['driving'].to(self.device_id)
        # print("source shape:", source.shape)    # 1,3,256,256

        # 1.使用appearance_extractor提取图像特征
        src_feature = self.appearance_extractor(source)
        # print("source appearance feature shape:", src_feature.shape)    # 1,32,16,64,64

        # 2-1.使用motion_extractor提取source的运动信息
        src_motion_output = self.motion_extractor(source)
        src_motion_dic = calculate_src_motion_dic(src_motion_output)    #转变成所需要的信息 (keypoints, canonical_kps, rotation, delta, scale, translation)
        src_canonical_kps = src_motion_dic['canonical_kps']             #单独提取出来, 因为计算driving的隐式关键点需要用到它
        src_motion_dic = dct2device(src_motion_dic, self.device_id)

        # 2-2.使用motion_extractor提取driving的运动信息
        drv_motion_output = self.motion_extractor(driving)
        drv_motion_dic = calculate_drv_motion_dic(drv_motion_output, src_canonical_kps) #转变成所需要的信息 (keypoints, rotation, delta, scale, translation)
        drv_motion_dic = dct2device(drv_motion_dic, self.device_id)

        # 3.生成src_kps, src_kps的自重建图像
        warped_dic_recons = self.warping_module(src_feature, src_motion_dic['keypoints'], src_motion_dic['keypoints'])
        generated_512_recons = self.spade_generator(warped_dic_recons['out'])     # B,256,64,64 -> B,3,512,512
        generated_512_recons = torch.nan_to_num(generated_512_recons, nan=1e-4, posinf=1e-4, neginf=1e-4)

        # 4-1.使用stitching module计算数据 TODO (放到util.py里)
        stitching_input = construct_stitching_input(src_motion_dic, drv_motion_dic, self.stitching_input_size)
        stitching_output = self.stitching_module(stitching_input)
        stitching_output = torch.nan_to_num(stitching_output, nan=0.0, posinf=0.0, neginf=0.0)

        # 4-2.根据stitching module的结果, 调整 drv_keypoints
        drv_kepoints = stitch_keypoints(drv_motion_dic['keypoints'], stitching_output)

        # 5.生成drv_kps, src_kps的重建图像
        warped_dic = self.warping_module(src_feature, drv_kepoints, src_motion_dic['keypoints'])
        generated_512 = self.spade_generator(warped_dic['out'])     # B,256,64,64 -> B,3,512,512
        generated_512 = torch.nan_to_num(generated_512, nan=1e-4, posinf=1e-4, neginf=1e-4)

        # -----------------------------------------------------------------
        # # 保存一些变量, 用来debug, TODO 之后注释掉
        # generated = {}
        # generated['src_256'] = source
        # generated['drv_256'] = driving
        # generated['generated_512'] = generated_512
        # generated['reconstruct_512'] = generated_512_recons

        # generated['ori_drv_kps'] = drv_motion_dic['keypoints']
        # generated['new_drv_kps'] = drv_kepoints

        # -----------------------------------------------------------------
        loss_values = {}

        if self.configs.loss_dic['faceid']: # FaceID Loss (Cosine Similarity)
            value = self.faceid_loss(generated_512, generated_512_recons)
            if not torch.isfinite(value):
                # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            loss_values['faceid'] = self.loss_weights['faceid'] * value

        if self.configs.loss_dic['pixel_l1']: # Masked Pixel-wise L1 Loss
            src_lmk_512 = x['source_lmk'].to(self.device_id) * 2
            src_face_masks = create_face_mask_adaptive( # [B,512,512], 1为脸部, 0为背景
                src_lmk_512, (512,512),
                top_ratio=0.8,
                side_extra_ratio=0.35,
                neck_keep_ratio=0.25,
            )
            src_background_mask = (1 - src_face_masks).unsqueeze(1)    # [B,1,H,W], 1为背景, 0为脸部
            background_diff = (generated_512 - generated_512_recons).abs() * src_background_mask  # [B,3,H,W]

            # # 保存一些变量, 用来debug, TODO 之后注释掉
            # generated['src_lmk_512'] = src_lmk_512
            # generated['src_background_mask'] = src_background_mask
            # generated['background_diff'] = background_diff

            denom = src_background_mask.sum() * 3   # 背景像素数 * 3通道
            if denom == 0:
                return torch.tensor(1e-5, device=generated_512_recons.device, dtype=generated_512_recons.dtype)
            value = background_diff.sum() / denom   # 归一化：只对背景区域求平均
            if not torch.isfinite(value):
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            loss_values['pixel_l1'] = self.loss_weights['pixel_l1'] * value

        if self.configs.loss_dic['delta_prior']: # Prior Loss for Stitching Outputs (delta for kps)
            # # L1 for 0~62 delta kps
            # value_1 = (stitching_output[..., :63]).abs().mean()
            # if not torch.isfinite(value_1):
            #     value_1 = torch.nan_to_num(value_1, nan=0.0, posinf=0.0, neginf=0.0)
            # L2 for tx,ty,delta scale)
            value_2 = ((stitching_output[..., :])**2).mean()
            if not torch.isfinite(value_2):
                value_2 = torch.nan_to_num(value_2, nan=0.0, posinf=0.0, neginf=0.0)
            loss_values['delta_prior'] = self.loss_weights['delta_prior'] * (value_2) #+value_1)

        return generated_512, loss_values  #, generated
