import torch
import numpy as np
import torch.nn as nn

from ...utils.timer import Timer
from ...utils.rprint import rlog as log
from ...utils.face_analysis_diy import FaceAnalysisDIY


class InsightFaceIDLoss(nn.Module):

    def __init__(self, device_id, insightface_root, image_size=(256,256), det_threshold=0.1, force_cpu=False):
        super(InsightFaceIDLoss, self).__init__()
        self.timer = Timer()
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
            allowed_modules=['detection', 'recognition'],
        )
        self.face_analysis.prepare(ctx_id=self.device_id, det_size=self.image_size, det_thresh=det_threshold)
        self.warmup(logging=False)


    def warmup(self, logging=True):
        self.timer.tic()
        img_bgr = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        self.face_analysis.get(img_bgr)
        elapse = self.timer.toc()
        if logging:
            log(f'InsightFaceIDLoss warmup time: {elapse:.3f}s')


    def tensor_to_bgr_numpy(self, img_tensor):
        """
        将 PyTorch 张量 (B, C, H, W) 转换为 insightface 需要的 BGR uint8 NumPy 数组列表
        """
        # 1.反归一化到 [0, 255] (输入张量范围在 [0, 1])
        img_tensor = img_tensor * 255
        img_tensor = img_tensor.clamp(0, 255)

        # 2.转换维度和数据类型
        img_tensor = img_tensor.permute(0, 2, 3, 1).byte() # B, H, W, C
        img_np = img_tensor.cpu().numpy()

        # 3.从 RGB 转换为 BGR (OpenCV使用BGR格式)
        img_bgr_list = [img[:, :, ::-1] for img in img_np]

        return img_bgr_list


    def get_embeddings(self, images_bgr):
        """从一批BGR格式的NumPy图像中提取人脸特征"""
        embeddings = []
        for img in images_bgr:
            # 使用 model.get() 获取人脸信息
            faces = self.face_analysis.get(img, flag_do_landmark_2d_106=False)

            if len(faces) != 0:
                # 默认使用检测到的第一张人脸(最大的)
                embeddings.append(faces[0].normed_embedding)    # .normed_embedding 是归一化后的特征向量
            else:
                # 如果没有检测到人脸，则添加一个零向量作为占位符
                # print("Warning: No face detected in one of the images.")
                embeddings.append(np.zeros(512, dtype=np.float16))

        return torch.from_numpy(np.array(embeddings, dtype=np.float16)).to(self.device)


    def forward(self, img_generated, img_origin):
        """ 计算 Face ID Loss
        :param img_generated: 生成的图像张量 (B, C, H, W)
        :param img_origin: 原始的图像张量 (B, C, H, W)
        """
        # 1.将PyTorch 张量转换为 InsightFace 需要的 NumPy 格式
        img_gen_np = self.tensor_to_bgr_numpy(img_generated)
        img_org_np = self.tensor_to_bgr_numpy(img_origin)

        # 2.提取特征嵌入
        emb_gen = self.get_embeddings(img_gen_np)
        emb_org = self.get_embeddings(img_org_np)

        # 3.计算余弦相似度损失
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        loss = torch.mean(1.0 - cos(emb_gen, emb_org))

        return loss
