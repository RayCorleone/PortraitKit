import torch
import numpy as np
import torch.nn as nn
from .utils import normalize_landmarks
from scipy.spatial.distance import cosine
from .face_analysis_diy import FaceAnalysisDIY


class InsightFaceMetric(nn.Module):

    def __init__(self, device_id, insightface_root, image_size=(256,256), det_threshold=0.1, force_cpu=False):
        super(InsightFaceMetric, self).__init__()
        self.device_id = device_id
        self.image_size = image_size

        if force_cpu:
            self.device = 'cpu'
            face_analysis_wrapper_provider = ["CPUExecutionProvider"]
        else:
            try:
                if torch.backends.mps.is_available():
                    self.device = "mps"
                    face_analysis_wrapper_provider = ["CPUExecutionProvider"]
                else:
                    self.device = "cuda"
                    face_analysis_wrapper_provider = ["CUDAExecutionProvider"]
            except:
                    self.device = "cuda"
                    face_analysis_wrapper_provider = ["CUDAExecutionProvider"]

        self.face_analysis = FaceAnalysisDIY(
            name='buffalo_l',
            root=insightface_root,
            providers=face_analysis_wrapper_provider,
            allowed_modules=['detection', 'recognition', 'landmark_2d_106'],
        )
        self.face_analysis.prepare(ctx_id=self.device_id, det_size=self.image_size, det_thresh=det_threshold)
        self.warmup(logging=False)


    def warmup(self, logging=True):
        img_bgr = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        self.face_analysis.get(img_bgr)
        if logging:
            print(f'InsightFaceMetric warmup done.')


    def prepare_img_for_insightface(self, img_rgb: np.ndarray) -> np.ndarray:
        """输入的数据在0~1之间"""
        img_rgb = np.clip(img_rgb * 255, 0, 255).astype(np.uint8)
        img_bgr = img_rgb[..., ::-1]   # 在最后一个维度上翻转通道
        return img_bgr


    def get_embedding(self, img_bgr):
        faces = self.face_analysis.get(img_bgr, flag_do_landmark_2d_106=False)

        if len(faces) != 0:
            # 默认使用检测到的第一张人脸(最大的)
            return faces[0].normed_embedding    # .normed_embedding 是归一化后的特征向量
        else:
            # 如果没有检测到人脸，则添加一个零向量作为占位符
            return np.zeros(512, dtype=np.float32)


    def get_embedding_and_lmk(self, img_bgr):
        H, W, _ = img_bgr.shape
        faces = self.face_analysis.get(img_bgr, flag_do_landmark_2d_106=True)

        if len(faces) != 0:
            # 默认使用检测到的第一张人脸(最大的)
            return {
                'embedding': faces[0].normed_embedding,
                'landmarks': normalize_landmarks(faces[0].landmark_2d_106, H, W)
            }
        else:
            # 如果没有检测到人脸，则用零向量作为占位符
            return {
                'embedding': np.zeros(512, dtype=np.float32),
                'landmarks': np.zeros((106,2), dtype=np.float32)
            }
    

    def calculate_CSIM(self, true_img_rgb, pred_img_rgb):
        true_img_bgr = self.prepare_img_for_insightface(true_img_rgb)
        pred_img_bgr = self.prepare_img_for_insightface(pred_img_rgb)

        true_embedding = self.get_embedding(true_img_bgr)
        pred_embedding = self.get_embedding(pred_img_bgr)
        
        # 计算 CSIM 余弦相似度损失
        csim = float(1 - cosine(true_embedding, pred_embedding))
        return csim


    def calculate_CSIM_and_LMD(self, true_img_rgb, pred_img_rgb):
        true_img_bgr = self.prepare_img_for_insightface(true_img_rgb)
        pred_img_bgr = self.prepare_img_for_insightface(pred_img_rgb)
    
        true_dict = self.get_embedding_and_lmk(true_img_bgr)
        pred_dict = self.get_embedding_and_lmk(pred_img_bgr)
        
        # 计算 CSIM 余弦相似度损失
        csim = float(1 - cosine(true_dict['embedding'], pred_dict['embedding']))

        # 计算 LMD (average landmark distance)
        dists = np.linalg.norm(true_dict['landmarks']-pred_dict['landmarks'], axis=1)
        lmd = float(np.mean(dists))
        return csim, lmd
