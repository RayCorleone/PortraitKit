import os
import yaml
import torch
import torch.nn.functional as F

from torch import nn
from datetime import datetime
from torchvision import models
from torchvision import transforms

from ..utils.helper import dct2device
from ..utils.camera import headpose_pred_to_degree

from .modules.vgg19 import Vgg19
from .modules.hopenet import Hopenet
from .modules.transform import Transform
from .modules.image_pyramid import ImagePyramid
from .modules.discriminator import Discriminator
from .modules.faceid_loss import InsightFaceIDLoss
from .util import create_face_mask_adaptive
from .util import load_model, normalize_landmarks, wing_loss
from .util import calculate_src_motion_dic, calculate_drv_motion_dic


class Stage1Generator(nn.Module):

    def __init__(self, disc_global=None, configs=None):
        super(Stage1Generator, self).__init__()

        self.configs = configs
        self.device_id = configs.device_id
        self.module_dic = {}    # 全部模块的字典
        self.model_configs = yaml.load(open(configs.models_config, 'r'), Loader=yaml.SafeLoader)
        self._init_generator_modules()  # Load 4 generator modules

        # Loss weights
        self.loss_weights = {
            "perceptual": configs.loss_weight_perceptual,
            "deformation": configs.loss_weight_deformation,
            "keypoint": configs.loss_weight_keypoint,
            "equivariance": configs.loss_weight_equivariance,
            "headpose": configs.loss_weight_headpose,
            "faceid": configs.loss_weight_faceid,
            "gen_global": configs.loss_weight_gen_global,
            "gan_feature": configs.loss_weight_gan_feature,
            "lmk_guide": configs.loss_weight_lmk_guide,
        }

        # Modules for perceptual loss
        if self.configs.loss_dic['perceptual']:
            self._init_vgg19()

            self.perceptual_scales = configs.perceptual_scales
            if self.perceptual_scales != [1]:
                self.use_image_pyramid = True
                self._init_image_pyramid()
            else:
                self.use_image_pyramid = False

        # Parameters for equivariance transformation
        if self.configs.loss_dic['equivariance']:
            self.transform_params = configs.transform_params

        # Modules for headpose loss (Hopenet and transform for hopenet)
        if self.configs.loss_dic['headpose']:
            self.transform_hopenet =  transforms.Compose([
                transforms.Resize(size=(224, 224)),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            self._init_hopenet()

        # Loss module for face embedding loss (cosine similarity)
        if self.configs.loss_dic['faceid']:
            self.faceid_loss = InsightFaceIDLoss(
                device_id = self.device_id,
                insightface_root=configs.insightface_root,
                image_size=(256,256),
            )

        # Discriminator for GANs Loss
        if self.configs.loss_dic['gen_global']:
            self.gan_mode = configs.gan_mode
            self.disc_global = disc_global  # Discriminator for global image

        # Landmark index for guiding keypoints
        if self.configs.loss_dic['lmk_guide']:
            self.wing_loss_w = configs.wing_loss_w
            self.wing_loss_eps = configs.wing_loss_eps
            self.lmk_indexes = configs.lmk_indexes
            self.num_lmk_guide = len(configs.lmk_indexes)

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


    def _init_hopenet(self):
        """加载hopenet用于计算headpose loss"""
        self.hopenet = Hopenet(models.resnet.Bottleneck, [3, 4, 6, 3], 66)
        hopenet_state_dict = torch.load(self.configs.hopenet_snapshot, weights_only=True)
        self.hopenet.load_state_dict(hopenet_state_dict)
        self.hopenet.to(self.device_id)           # 移动到指定设备上
        self.module_dic['Hopenet'] = self.hopenet # 添加模型到self.module_dic中
        print("-INIT: Hopenet for headpose loss initialized.")


    def _init_vgg19(self):
        """加载vgg19用于计算perceptual loss"""
        self.vgg19 = Vgg19()
        self.vgg19.to(self.device_id)           # 移动到指定设备上
        self.module_dic['VGG19'] = self.vgg19   # 添加模型到self.module_dic中
        print("-INIT: VGG19 for perceptual loss initialized.")


    def _init_image_pyramid(self):
        """加载ImagePyramid用来构建图像金字塔, 以计算perceptual loss"""
        self.pyramid = ImagePyramid(self.perceptual_scales, num_channels=3)
        self.pyramid.to(self.device_id)             # 移动到指定设备上
        self.module_dic['Pyramid'] = self.pyramid   # 添加模型到self.module_dic中
        print(f"-INIT: ImagePyramid for perceptual loss initialized, scales {self.perceptual_scales}.")


    def _set_requires_grad(self):
        """统一设置各个模块的参数是否需要记录梯度"""
        for module in self.module_dic:
            if self.configs.train_module_dic[module] == False:
                for param in self.module_dic[module].parameters():
                    param.requires_grad = False


    def save_generators(self, version=None):
        if version != None:
            folder = os.path.join(self.configs.checkpoint_root, f"ckpt_{version}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            folder = os.path.join(self.configs.checkpoint_root, f'ckpt_{timestamp}')
        os.makedirs(folder, exist_ok=True)

        torch.save(self.motion_extractor.state_dict(), os.path.join(folder, f"motion_extractor.pth"))
        torch.save(self.appearance_extractor.state_dict(), os.path.join(folder, f"appearance_feature_extractor.pth"))
        torch.save(self.warping_module.state_dict(), os.path.join(folder, f"warping_module.pth"))
        torch.save(self.spade_generator.state_dict(), os.path.join(folder, f"spade_generator.pth"))

        print(f'-SAVE: 4 generators saved in {folder} at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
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

        # 3.使用warping_module来生成原始图像/特征
        warped_dic = self.warping_module(src_feature, drv_motion_dic['keypoints'], src_motion_dic['keypoints']) #{occlusion_map, deformation, output}
        # print(f"warped_dic keys: {warped_dic.keys()}")

        # 4.使用spade_generator来实现图像生成
        generated_512x512 = self.spade_generator(warped_dic['out'])     # B,256,64,64 -> B,3,512,512
        generated_512x512 = torch.nan_to_num(generated_512x512, nan=1e-4, posinf=1e-4, neginf=1e-4)
        generated_256x256 = F.interpolate(generated_512x512, size=(256, 256), mode='bilinear', align_corners=False)

        # -----------------------------------------------------------------
        # 保存一些变量, 用来debug, TODO 之后注释掉
        # generated = {}
        # generated['drv_256x256'] = driving
        # generated['drv_keypoints'] = drv_motion_dic['keypoints']

        # -----------------------------------------------------------------
        # 全部 Generator 的损失
        G_loss_values = {}

        if self.configs.loss_dic['perceptual']: # Perceptual Loss
            # ---------------------------------------------------------------------
            # 脸部图像的perceptual损失: driving和generated_256x256 + 脸部mask
            drv_lmk_256 = x['driving_lmk'].to(self.device_id)
            drv_face_masks = create_face_mask_adaptive( # [B,256,256], 1为脸部, 0为背景
                drv_lmk_256, (256,256),
                top_ratio=0.9,
                side_extra_ratio=0.6,
                neck_keep_ratio=0.6,
            )
            drv_face_masks = drv_face_masks.unsqueeze(1)    # [B,1,256,256], 1为脸部, 0为背景
            driving_face = driving * drv_face_masks
            generated_256x256_face = generated_256x256 * drv_face_masks

            face_value = 0
            # 构建相同格式和image_real和fake
            if self.use_image_pyramid:  # pyramid返回的 {"prediction_1": image}
                image_real = self.pyramid(driving_face)
                image_fake = self.pyramid(generated_256x256_face)
            else:
                image_real = {"prediction_1": driving_face}
                image_fake = {"prediction_1": generated_256x256_face}

            for scale in self.perceptual_scales:
                feat_r = self.vgg19(image_real[f"prediction_{scale}"])
                feat_f = self.vgg19(image_fake[f"prediction_{scale}"])

                for i, weight in enumerate(self.loss_weights['perceptual']):
                    value = torch.abs(feat_f[i]-feat_r[i].detach()).mean()
                    if not torch.isfinite(value):
                        # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    face_value += weight * value

            # ---------------------------------------------------------------------
            # 背景图像的perceptual损失: source和generated_256x256 + 背景mask
            src_lmk_256 = x['source_lmk'].to(self.device_id)
            src_face_masks = create_face_mask_adaptive( # [B,256,256], 1为脸部, 0为背景
                src_lmk_256, (256,256),
                top_ratio=0.9,
                side_extra_ratio=0.6,
                neck_keep_ratio=0.6,
            )
            src_background_mask = (1 - src_face_masks).unsqueeze(1)    # [B,1,256,256], 1为背景, 0为脸部
            source_background = source * src_background_mask
            generated_256x256_background = generated_256x256 * src_background_mask

            background_value = 0
            # 构建相同格式和image_real和fake
            if self.use_image_pyramid:  # pyramid返回的 {"prediction_1": image}
                image_real = self.pyramid(source_background)
                image_fake = self.pyramid(generated_256x256_background)
            else:
                image_real = {"prediction_1": source_background}
                image_fake = {"prediction_1": generated_256x256_background}

            for scale in self.perceptual_scales:
                feat_r = self.vgg19(image_real[f"prediction_{scale}"])
                feat_f = self.vgg19(image_fake[f"prediction_{scale}"])

                for i, weight in enumerate(self.loss_weights['perceptual']):
                    value = torch.abs(feat_f[i]-feat_r[i].detach()).mean()
                    if not torch.isfinite(value):
                        # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    background_value += weight * value

            G_loss_values['perceptual'] = 0.7*background_value + face_value

        if self.configs.loss_dic['deformation']: # Deformation Piror Loss (L1 Norm)
            exp = drv_motion_output['exp']
            exp = torch.nan_to_num(exp, nan=0.0, posinf=0.0, neginf=0.0)
            value = torch.norm(exp, p=1, dim=-1).mean()
            G_loss_values['deformation'] = self.loss_weights['deformation'] * value

        if self.configs.loss_dic['keypoint']: # Keypoint Piror Loss (Pairwise Distance + Average Depth)
            kp = drv_motion_dic['keypoints']
            kp = torch.nan_to_num(kp, nan=0.0, posinf=0.0, neginf=0.0)
            value_total = 0
            for i in range(kp.shape[1]):
                for j in range(kp.shape[1]):
                    dist = F.pairwise_distance(kp[:, i, :], kp[:, j, :], p=2, keepdim=True) ** 2
                    dist = 0.1 - dist   # set Dt = 0.1
                    dd = torch.gt(dist, 0)  # True where dist is greater than 0 and False elsewhere
                    value = (dist * dd).mean()
                    value_total += value

            kp_mean_depth = kp[:, :, -1].mean(-1)
            value_depth = torch.abs(kp_mean_depth - 0.33).mean()    # set Zt = 0.33
            value_total += value_depth
            G_loss_values['keypoint'] = self.loss_weights['keypoint'] * value_total

        if self.configs.loss_dic['equivariance']: # Implicit Keypoints Equivariance Loss
            transform = Transform(  # 随机的 Affine 变化 + TPS变化
                bs = driving.shape[0],  # batch size
                sigma_affine=self.transform_params["sigma_affine"],
                sigma_tps=self.transform_params["sigma_tps"],
                points_tps=self.transform_params["points_tps"],
            )
            trans_drv = transform.transform_frame_inverse(driving)
            trans_drv_motion_output = self.motion_extractor(trans_drv)
            trans_drv_motion_dic = calculate_drv_motion_dic(trans_drv_motion_output, src_canonical_kps, keypoints_only=True)
            trans_drv_motion_dic = dct2device(trans_drv_motion_dic, self.device_id)

            drv_keypoints_2d = torch.nan_to_num(drv_motion_dic['keypoints'][:,:,:2], nan=0.0, posinf=0.0, neginf=0.0)
            trans_drv_keypoints_2d = torch.nan_to_num(trans_drv_motion_dic['keypoints'][:,:,:2], nan=0.0, posinf=0.0, neginf=0.0)
            trans_drv_keypoints_2d_warped = transform.warp_coordinates_forward(trans_drv_keypoints_2d)
            trans_drv_keypoints_2d_warped = torch.nan_to_num(trans_drv_keypoints_2d_warped, nan=0.0, posinf=0.0, neginf=0.0)
            value = torch.abs(drv_keypoints_2d - trans_drv_keypoints_2d_warped).mean()
            G_loss_values['equivariance'] = self.loss_weights["equivariance"] * value

            # 保存一些变量, 用来debug, TODO 之后注释掉
            # generated['trans_drv_256x256'] = trans_drv
            # generated['trans_drv_keypoints'] = trans_drv_motion_dic['keypoints']

        if self.configs.loss_dic['headpose']: # Headpose Loss
            driving_224x224 = self.transform_hopenet(driving)
            yaw_gt, pitch_gt, roll_gt = self.hopenet(driving_224x224)
            yaw_gt = headpose_pred_to_degree(yaw_gt)
            pitch_gt = headpose_pred_to_degree(pitch_gt)
            roll_gt = headpose_pred_to_degree(roll_gt)

            yaw, pitch, roll = drv_motion_dic['yaw'].squeeze(-1), drv_motion_dic['pitch'].squeeze(-1), drv_motion_dic['roll'].squeeze(-1)
            value = torch.abs(yaw - yaw_gt).mean() + torch.abs(pitch - pitch_gt).mean() + torch.abs(roll - roll_gt).mean()
            G_loss_values['headpose'] = self.loss_weights['headpose'] * value

            # 保存一些变量, 用来debug, TODO 之后注释掉
            # generated['yaw_pitch_roll'] = {'gt': (yaw_gt, pitch_gt, roll_gt), 'pred': (yaw, pitch, roll)}

        if self.configs.loss_dic['faceid']: # FaceID Loss (Cosine Similarity)
            value = self.faceid_loss(generated_256x256, source)
            if not torch.isfinite(value):
                # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            G_loss_values['faceid'] = self.loss_weights['faceid'] * value

        if self.configs.loss_dic['gen_global']: # Global GANs Loss for Generators
            ori_feature_maps, _ = self.disc_global(driving)
            gen_feature_maps, gen_prediction_map = self.disc_global(generated_256x256)

            # Global GANs Loss for Generators
            value_total = 0
            if self.gan_mode == 'hinge':
                value = -torch.mean(gen_prediction_map)
            elif self.gan_mode == 'ls':
                value = ((1 - gen_prediction_map) ** 2).mean()
            else:
                raise ValueError(f'Unexpected gan_mode {self.gan_mode}')
            if not torch.isfinite(value):
                # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            value_total += self.loss_weights['gen_global'] * value
            G_loss_values['gen_global'] = value_total

            # Feature Matching Loss of Discriminators for Generators
            if self.configs.loss_dic['gan_feature']:
                value_total = 0
                for i, (a,b) in enumerate(zip(ori_feature_maps, gen_feature_maps)):
                    if self.loss_weights['gan_feature'][i] == 0:
                        continue
                    value = torch.abs(a - b).mean()
                    if not torch.isfinite(value):
                        # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
                    value_total += self.loss_weights['gan_feature'][i] * value
                G_loss_values['gan_feature'] = value_total

        if self.configs.loss_dic['lmk_guide']: # Landmark guided Wing Loss
            src_lmk = torch.nan_to_num(x['source_lmk'][:, self.lmk_indexes, :], nan=0.0, posinf=0.0, neginf=0.0)
            drv_lmk = torch.nan_to_num(x['driving_lmk'][:, self.lmk_indexes, :], nan=0.0, posinf=0.0, neginf=0.0)
            ori_src_lmk  = normalize_landmarks(src_lmk, 256, 256).to(self.device_id)
            ori_drv_lmk = normalize_landmarks(drv_lmk, 256, 256).to(self.device_id)
            pred_src_lmk = src_motion_dic['keypoints'][:, :self.num_lmk_guide, :2]
            pred_drv_lmk = drv_motion_dic['keypoints'][:, :self.num_lmk_guide, :2]

            loss_src = wing_loss(pred_src_lmk, ori_src_lmk, self.wing_loss_w, self.wing_loss_eps, 'sum')
            loss_drv = wing_loss(pred_drv_lmk, ori_drv_lmk, self.wing_loss_w, self.wing_loss_eps, 'sum')
            B, N, _ = pred_drv_lmk.shape
            value = (loss_src + loss_drv) / (2*N*B)
            G_loss_values['lmk_guide'] = self.loss_weights['lmk_guide'] * value

            # 保存一些变量, 用来debug, TODO 之后注释掉
            # generated['ori_src_lmk'] = ori_src_lmk
            # generated['pred_src_lmk'] = pred_src_lmk
            # generated['ori_drv_lmk'] = ori_drv_lmk
            # generated['pred_drv_lmk'] = pred_drv_lmk

        return generated_512x512, G_loss_values #, generated


class Stage1Discriminator(nn.Module):

    def __init__(self, configs=None):
        super(Stage1Discriminator, self).__init__()
        self.configs = configs
        self.device_id = configs.device_id
        self.gan_mode = configs.gan_mode
        self.ckpt_D_global = configs.checkpoint_D_global
        model_configs = yaml.load(open(configs.models_config, 'r'), Loader=yaml.SafeLoader)
        self._init_discriminators(model_configs)
        self.loss_weights = {
            "disc_global": configs.loss_weight_disc_global,
        }
        self.zero_tensor = None


    def _init_discriminators(self, model_config):
        model_params = model_config['model_params']['discriminator_global_params']
        model = Discriminator(**model_params).to(self.device_id)
        if os.path.exists(self.ckpt_D_global):
            model.load_state_dict(torch.load(self.ckpt_D_global, weights_only=True, map_location=lambda storage, loc: storage))
        self.disc_global = model
        print("-INIT: Discriminator for global image initialized.")


    def save_discriminators(self, version=None):
        if version != None:
            folder = os.path.join(self.configs.checkpoint_root, f"ckpt_{version}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            folder = os.path.join(self.configs.checkpoint_root, f'ckpt_{timestamp}')
        os.makedirs(folder, exist_ok=True)
        torch.save(self.disc_global.state_dict(), os.path.join(folder, f"discriminator_global.pth"))
        print(f'-SAVE: Discriminator for global saved in {folder} at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        return folder


    def get_zero_tensor(self, input):
        if self.zero_tensor is None:
            self.zero_tensor = torch.FloatTensor(1).fill_(0).cuda()
            self.zero_tensor.requires_grad_(False)
        return self.zero_tensor.expand_as(input)


    def forward(self, original, generated):
        D_loss_values = {}
        original = original.to(self.device_id)
        generated = generated.to(self.device_id)

        if self.configs.loss_dic['disc_global']:    # Global GANs Loss for Discriminators
            _, ori_prediction_map = self.disc_global(original)
            _, gen_prediction_map = self.disc_global(generated)

            value_total = 0
            if self.gan_mode == 'hinge':
                value = -torch.mean(torch.min(ori_prediction_map-1, self.get_zero_tensor(ori_prediction_map))) - torch.mean(torch.min(-gen_prediction_map-1, self.get_zero_tensor(gen_prediction_map)))
            elif self.gan_mode == 'ls':
                value = ((1 - ori_prediction_map) ** 2 + gen_prediction_map ** 2).mean()
            else:
                raise ValueError(f'Unexpected gan_mode {self.gan_mode}')

            if not torch.isfinite(value):
                # print(f"-WARNING: perceptual[{i}] is {value}, skip this term.")
                value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            value_total += self.loss_weights['disc_global'] * value

            D_loss_values['disc_global'] = value_total

        return D_loss_values
