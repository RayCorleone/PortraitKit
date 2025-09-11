import torch

from ..utils.io import contiguous
from ..utils.face_analysis_diy import FaceAnalysisDIY
from ..utils.human_landmark_runner import LandmarkRunner as HumanLandmark
from ..utils.crop import crop_image, parse_bbox_from_landmark, crop_image_by_bbox

from .util import rgb2bgr, is_valid_array
from .config.train_cropper_config import TrainCropperConfig


class TrainCropper(object):
    """ 根据landmark剪裁人脸, 用于DataLoader中
     NOTE 所剪裁的图像尺寸为256x256, 返回的landmark空间也是基于256x256的图像空间
     NOTE 输入图像的值范围应该是0~255的图像, 输出结果也是0~255
    """

    def __init__(self, config=TrainCropperConfig()):
        self.device_id = config.device_id
        self.face_det_thresh = config.face_det_thresh
        self.face_sort_method = config.face_sort_method

        self._init_modules(
            insightface_root=config.insightface_root,
            landmark_ckpt_path=config.landmark_ckpt_path,
            force_cpu=config.flag_force_cpu,
            det_threshold=config.detection_thresh,
        )

        # 依据landmark剪裁人脸的图像参数
        self.crop_dsize = config.dsize
        self.crop_scale = config.scale
        self.vx_ratio = config.vx_ratio
        self.vy_ratio = config.vy_ratio
        self.flag_do_rot = config.flag_do_rot

    # [INIT] 初始化剪裁器所用的网络
    def _init_modules(self, insightface_root, landmark_ckpt_path, force_cpu, det_threshold):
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

        self.face_analysis_wrapper = FaceAnalysisDIY(
            name="buffalo_l",
            root=insightface_root,
            providers=face_analysis_wrapper_provider,
            allowed_modules=['detection', 'landmark_2d_106'],
        )
        self.face_analysis_wrapper.prepare(ctx_id=self.device_id, det_size=(512,512), det_thresh=det_threshold)

        self.human_landmark_runner = HumanLandmark(
            ckpt_path=landmark_ckpt_path,
            onnx_provider=self.device,
            device_id=self.device_id,
        )
        self.face_analysis_wrapper.warmup(logging=False)
        self.human_landmark_runner.warmup(logging=False)
        print('-INFO: FaceAnalysisDIY and HumanLandmark modules loaded & warmed up.')

    # [Insightface - Detection] 使用Insightface返回首要人脸bbox+检测106关键点
    def get_face_and_lmk_106(self, rgb_image, face_det_thresh=0.4, face_sort_method='large-small'):
        """RETURN: {'bbox', 'det_score', 'landmark_2d_106', 'kps'}"""
        faces = self.face_analysis_wrapper.get(
            contiguous(rgb2bgr(rgb_image)),
            flag_do_landmark_2d_106=True,
            direction=face_sort_method,
        )
        if len(faces)==0:
            # print(f"-NOTICE: No face detected.")
            return None
        elif faces[0]['det_score'] < face_det_thresh:
            # print(f'-NOTICE: Detected score for face is too low ({faces[0]['det_score']:.3f}).')
            return None
        else:
            return faces[0]

    # [Landmark Detector] 获取人脸landmark_203
    def get_landmark_203(self, rgb_image, face_det_thresh=0.4, face_sort_method='large-small'):
        face = self.get_face_and_lmk_106(rgb_image, face_det_thresh, face_sort_method)
        if face == None:    # 没有检测到人脸/置信度不够高
            return None
        landmark_203 = self.human_landmark_runner.run(rgb_image, face['landmark_2d_106'])
        return landmark_203

    # [crop image 1] 剪裁并对齐单张图片 (双眼水平, 消除头部的roll)
    def crop_image_with_align(self, frame_rgb, ret_mask_c2o=False):
        """剪裁后的图像人眼水平, 消除了头部的roll
         NOTE 未检测到人脸时, 返回None
        """
        # 1.标定landmark
        landmark_203 = self.get_landmark_203(frame_rgb, self.face_det_thresh, self.face_sort_method)
        if not is_valid_array(landmark_203):
            return None

        # 2.根据人脸landmark进行剪裁 (256x256)
        croped_result = crop_image(
            frame_rgb,          # ndarray
            landmark_203,
            dsize=self.crop_dsize,
            scale=self.crop_scale,
            vx_ratio=self.vx_ratio,
            vy_ratio=self.vy_ratio,
            flag_do_rot=self.flag_do_rot,
        )

        # 3.保存剪裁后的lmk和frame
        result = {
            'frame_crop': croped_result['img_crop'],    # 256x256的人脸剪裁图像
            'lmk_crop': croped_result['pt_crop'],       # 转化到256x256图像上的landmark_203
        }
        if ret_mask_c2o:
            result['M_c2o'] = croped_result['M_c2o']    # 从剪裁图(crop)坐标->原图(original)坐标的3x3变换矩阵

        return result

    # [crop image 2] 剪裁单张图片 (保持原有的angle, 不将双眼放到水平位置)
    def crop_image_without_align(self, frame_rgb, ret_mask_c2o=False):
        """只根据bbox剪裁人脸, 不对齐人脸(不消除头部的roll)
         NOTE 未检测到人脸时, 返回None
        """
        # 1.标定landmark
        landmark_203 = self.get_landmark_203(frame_rgb, self.face_det_thresh, self.face_sort_method)
        if not is_valid_array(landmark_203):
            return None

        # 2.根据landmark计算原图尺寸上的bounding box
        ret_bbox = parse_bbox_from_landmark(
            landmark_203,
            scale=self.crop_scale,
            vx_ratio=self.vx_ratio,
            vy_ratio=self.vy_ratio,)["bbox"]
        bbox = [ret_bbox[0, 0], ret_bbox[0, 1], ret_bbox[2, 0], ret_bbox[2, 1],]

        # 3.根据bbox剪裁图像 (256x256)
        croped_result = crop_image_by_bbox(
            frame_rgb,
            bbox,
            lmk=landmark_203,
            dsize=self.crop_dsize,
            flag_rot=False,
            borderValue=(0, 0, 0),
        )

        # 4.保存剪裁后的lmk和frame
        result = {
            'frame_crop': croped_result['img_crop'],    # 256x256的人脸剪裁图像
            'lmk_crop': croped_result['lmk_crop'],       # 转化到256x256图像上的landmark_203
        }
        if ret_mask_c2o:
            result['M_c2o'] = croped_result['M_c2o']    # 从剪裁图(crop)坐标->原图(original)坐标的3x3变换矩阵

        return result

    # [crop video 1] 批量剪裁并对齐视频帧 (NOTE 当有的视频帧中没有人脸时, 剪裁的图像和landmark是标准模板位置)
    def crop_video_with_align(self, frame_rgb_list, ret_mask_c2o=False):
        frame_rgb_crop_lst = [] # 256x256的人脸剪裁图像
        lmk_crop_lst = []       # 转化到256x256图像上的landmark
        if ret_mask_c2o:        # 从剪裁图(crop)坐标->原图(original)坐标的3x3变换矩阵
            mask_c2o_lst = []   # TODO 这里的mask是256x256->原图的变换矩阵, 要想变成512的要乘一个scale矩阵

        for idx, frame_rgb in enumerate(frame_rgb_list):
            # 1.标定landmark
            if len(lmk_crop_lst) == 0:
                cur_landmark_203 = self.get_landmark_203(frame_rgb, self.face_det_thresh, self.face_sort_method)
                if is_valid_array(cur_landmark_203):
                    lmk_crop_lst.append(cur_landmark_203)
            else:
                pre_landmark_203 = lmk_crop_lst[-1]
                cur_landmark_203 = self.human_landmark_runner.run(frame_rgb, pre_landmark_203)

            # 2.根据人脸landmark进行剪裁 (256x256)
            croped_result = crop_image(
                frame_rgb,          # ndarray
                cur_landmark_203,
                dsize=self.crop_dsize,
                scale=self.crop_scale,
                vx_ratio=self.vx_ratio,
                vy_ratio=self.vy_ratio,
                flag_do_rot=self.flag_do_rot,
            )

            # 3.保存剪裁后的lmk和frame
            frame_rgb_crop_lst.append(croped_result['img_crop'])
            lmk_crop_lst.append(croped_result['pt_crop'])
            if ret_mask_c2o:
                mask_c2o_lst.append(croped_result['M_c2o'])

        result = {
            'frame_crop_lst': frame_rgb_crop_lst,
            'lmk_crop_lst': lmk_crop_lst,
        }
        if ret_mask_c2o:
            result['M_c2o_lst'] = mask_c2o_lst

        return result
