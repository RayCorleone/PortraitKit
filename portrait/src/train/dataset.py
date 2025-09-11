import os
import random
import imageio
import numpy as np
from collections import Counter
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from ..utils.helper import is_video, is_image
from ..utils.io import load_video, load_image_rgb, resize_to_limit

from .cropper import TrainCropper
from .config.train_cropper_config import TrainCropperConfig


def read_all_frames_rgb(file_path):
    """读取并返回文件的所有帧"""
    if is_video(file_path):
        rgb_list = load_video(file_path, n_frames=-1)    # 视频直接读取为帧列表
    elif is_image(file_path):
        rgb_image = load_image_rgb(file_path)
        rgb_list = [rgb_image]              # 图像的话自生成
    else:
        raise Exception(f"-ERROR: Unknown file extensions {file_path}" )
    return rgb_list


def read_random_n_frames_rgb(file_path, n=2, head_tail=False):
    """读取并返回随机N帧 (减少读取时的内存开销)"""
    if is_video(file_path):
        # 先选择要保存的帧idx
        reader = imageio.get_reader(file_path, "ffmpeg")
        n_frames = reader.count_frames()
        if head_tail and n==1:
            chosen_idx = [0]
        else:
            chosen_idx = np.array([0, n_frames - 1]) if head_tail else np.sort(np.random.choice(n_frames, replace=True, size=n))
        idx_counter = Counter(chosen_idx)   # 统计每个 idx 出现次数

        # 再逐帧读取, 保存到list中
        rgb_list = []
        for idx, frame_rgb in enumerate(reader):
            if idx in chosen_idx:
                count = idx_counter[idx]    # 获取当前 idx 的数量
                rgb_list.extend([frame_rgb]*count)  # 添加 count 个该元素
            elif idx > chosen_idx[-1]:
                break

    elif is_image(file_path):
        rgb_image = load_image_rgb(file_path)   # 图像的话自生成
        if head_tail and n==1:
            rgb_list = [rgb_image]
        else:
            rgb_list = [rgb_image]*2 if head_tail else [rgb_image]*n

    else:
        raise Exception(f"-ERROR: Unknown file extensions {file_path}" )

    return rgb_list


class FramesDataset(Dataset):
    """ item x: {
            'flag_aligned': bool,       # True if src&drv is aligned
            'source': source_rgb,       # shape: (3, 256, 256), 0~1(float32)
            'source_lmk': src_lmk_203,  # shape: (203,2)
            'driving': driving_rgb,     # shape: (3, 256, 256), 0~1(float32)
            'driving_lmk': drv_lmk_203, # shape: (203,2)
        }
    """
    def __init__(self,
            video_dirs,     # 存储视频数据的多个根目录
            image_dirs,     # 存储图像数据的多个根目录
            is_train=True,  # 是否为训练集
            cross_id=False, # 是否跨视频/图像训练   (TODO 考虑一下跨ID时align_ratio的值)
            align_ratio=0.7,    # 对source和driving进行对齐操作的数据占比

            random_seed=43,
            test_size=0.1,
            cropper_config=TrainCropperConfig(),
            video_repeat_times = 1,   # 视频帧数多, 乘以一定比例以提高视频数据被选择的概率
        ):
        self.video_dirs = video_dirs if isinstance(video_dirs, list) else [video_dirs]
        self.image_dirs = image_dirs if isinstance(image_dirs, list) else [image_dirs]
        self.is_train = is_train
        self.cross_id = cross_id
        self.align_ratio = align_ratio
        self.cropper = TrainCropper(cropper_config)

        # 添加视频数据
        self.videos = []
        for video_dir in self.video_dirs:
            if not os.path.exists(video_dir):
                raise FileNotFoundError(f"!ERROR: Video directory {video_dir} does not exist.")
            self.videos.extend([os.path.join(video_dir, fname) for fname in os.listdir(video_dir)])
        print(f"-NOTICE: Found {len(self.videos)} videos in {len(self.video_dirs)} folders.")

        # 添加图像数据
        self.images = []
        for image_dir in self.image_dirs:
            if not os.path.exists(image_dir):
                raise FileNotFoundError(f"!ERROR: Image directory {image_dir} does not exist.")
            self.images.extend([os.path.join(image_dir, fname) for fname in os.listdir(image_dir)])
        print(f"-NOTICE: Found {len(self.images)} images in {len(self.image_dirs)} folders.")

        # 随机划分训练集和测试集
        print(f"-NOTICE: FramesDataset is using random train-test split, seed {random_seed}, test size {test_size}.")
        train_videos, test_videos = train_test_split(self.videos, random_state=random_seed, test_size=test_size)
        train_images, test_images = train_test_split(self.images, random_state=random_seed, test_size=test_size)

        # 更新视频和图像列表
        self.videos = train_videos if is_train else test_videos
        self.images = train_images if is_train else test_images

        # NOTE 目前数据集对待Video和Image的方法: 按比例合并(+打乱训练)到一起形成 self.data
        if self.is_train:
            self.data = self.videos*video_repeat_times + self.images
            random.shuffle(self.data)
        else:
            self.data = self.videos + self.images
        print(f"-NOTICE: FramesDataset [{'train' if is_train else 'test' }] has {len(self.data)} items after merging videos*{video_repeat_times} and images.")


    def __len__(self):
        return len(self.data)


    def __getitem__(self, idx):
        item = {}
        # print(f"corss id? {self.cross_id}")

        try:
            if self.cross_id:   # 跨ID训练, source是idx对应的data, driving是随机选取的data
                path_1 = self.data[idx]
                frames_rgb_1 = read_random_n_frames_rgb(path_1, 1, (not self.is_train))
                source_ori = np.array(frames_rgb_1[0], dtype='float32')

                path_2 = self.data[np.random.randint(len(self.data))]
                frames_rgb_2 = read_random_n_frames_rgb(path_2, 1, (not self.is_train))
                driving_ori = np.array(frames_rgb_2[0], dtype='float32')
                # print(f"{path_1} | {path_2}")

            else:   # 不跨ID训练, 直接从data中读取一条数据出来
                # 读取当前data, 从frames中随机选两个出来(训练) 或 选首帧和末帧(测试)
                path = self.data[idx]
                frames_rgb = read_random_n_frames_rgb(path, 2, (not self.is_train))
                source_ori  = np.array(frames_rgb[0], dtype='float32')
                driving_ori = np.array(frames_rgb[1], dtype='float32')

            # 使用cropper进行剪裁 + 生成landmark
            source_ori  = resize_to_limit(source_ori, 720, 2)
            driving_ori = resize_to_limit(driving_ori, 720, 2)
            if self.is_train and (random.random() < self.align_ratio):  # 训练时有align_ratio的概率对齐
                flag_aligned = True
                dic_source  = self.cropper.crop_image_with_align(source_ori, ret_mask_c2o=False)
                dic_driving = self.cropper.crop_image_with_align(driving_ori, ret_mask_c2o=False)
            else:   # 训练时有(1-align_ratio)的概率不对齐, 测试时全部不对齐
                flag_aligned = False
                dic_source  = self.cropper.crop_image_with_align(source_ori, ret_mask_c2o=False)
                dic_driving = self.cropper.crop_image_without_align(driving_ori, ret_mask_c2o=False)

            # 构建输出的数据
            # NOTE 检测不到人脸时, dic_source/dic_driving是None, 直接返回一个None(表示数据不合格)
            if (dic_source != None) and (dic_driving != None):
                item['flag_aligned'] = flag_aligned
                item['source'] = np.clip(dic_source['frame_crop'].transpose((2, 0, 1))/255.0, 0, 1)     #转化并剪裁至 0~1
                item['source_lmk'] = dic_source['lmk_crop']
                item['driving'] = np.clip(dic_driving['frame_crop'].transpose((2, 0, 1))/255.0, 0, 1)   #转化并剪裁至 0~1
                item['driving_lmk'] = dic_driving['lmk_crop']
                return item
            print(f"-WARNING: {idx} data sample has no face, return None.")
            return None
        except Exception as e:
            print(f"-ERROR: Data {idx}-{self.data[idx]} has error msg: {e}")
            return None


class DatasetRepeater(Dataset):

    def __init__(self, dataset, num_repeats=10):
        self.dataset = dataset
        self.num_repeats = num_repeats

    def __len__(self):
        return self.num_repeats * self.dataset.__len__()

    def __getitem__(self, idx):
        return self.dataset[idx % self.dataset.__len__()]
