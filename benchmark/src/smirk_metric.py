import os
import cv2
import torch
import numpy as np
import torch.nn as nn
from .smirk.src.smirk_encoder import SmirkEncoder


class SmirkMetric(nn.Module):

    def __init__(self, device, ckpt_path, exp_keys=['exp']):
        super(SmirkMetric, self).__init__()
        self.device = device
        self.exp_keys = exp_keys
        self.smirk_encoder = SmirkEncoder().to(device)
        if not os.path.exists(ckpt_path):
            raise ValueError(f"!ERROR: weight file for SMIRK not exist: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, weights_only=True)
        # checkpoint includes both smirk_encoder and smirk_generator
        checkpoint_encoder = {k.replace('smirk_encoder.', ''): v for k, v in checkpoint.items() if 'smirk_encoder' in k}
        self.smirk_encoder.load_state_dict(checkpoint_encoder)
        self.smirk_encoder.eval()

    
    def prepare_img_for_smirk(self, img_rgb: np.ndarray) -> torch.Tensor:
        """输入的数据在0~1之间"""
        img_rgb = cv2.resize(img_rgb, (224, 224))
        img_rgb = torch.tensor(img_rgb).permute(2,0,1).unsqueeze(0).float()
        return img_rgb.to(self.device)


    def get_pose_and_exp(self, img_rgb):
        with torch.no_grad():
            outputs = self.smirk_encoder(img_rgb)
        
        dic = {'pose': outputs['pose_params'],}
        if 'exp' in self.exp_keys:
            dic['exp'] = outputs['expression_params']
        if 'eyelid' in self.exp_keys:
            dic['eyelid'] = outputs['eyelid_params']
        if 'jaw' in self.exp_keys:
            dic['jaw'] = outputs['jaw_params']
            
        return dic
       

    def calculate_AED_and_APD(self, true_img_rgb, pred_img_rgb):
        true_img_224 = self.prepare_img_for_smirk(true_img_rgb)
        pred_img_224 = self.prepare_img_for_smirk(pred_img_rgb)

        true_dict = self.get_pose_and_exp(true_img_224)
        pred_dict = self.get_pose_and_exp(pred_img_224)
        
        # 计算 APD
        apd = torch.mean(torch.abs(true_dict['pose'] - pred_dict['pose'])).item()

        # 计算 LMD (average landmark distance)
        dists = []
        for k in true_dict.keys():
            if k == 'pose':
                continue
            d = torch.mean(torch.abs(true_dict[k] - pred_dict[k]))
            dists.append(d)
        aed = torch.mean(torch.stack(dists)).item()
        return aed, apd
