"""确保数据集中的各个帧都可以检测到人脸和landmark, 否则dataset效率较低, 训练不稳定"""
import os
import json
import shutil
import random
import imageio
import multiprocessing as mp

from functools import partial
from datetime import datetime
from time import time as timer
from rich.progress import track

from ..train.util import send_email
from ..train.dataset import read_all_frames_rgb
from ..train.cropper import TrainCropper
from ..train.config.train_cropper_config import TrainCropperConfig


FACE_DET_THRESH = 0.3
MIN_FACE_BBOX_RATIO = 0.25
MIN_FACE_BBOX_PIXEL = 50

SCREENED_ROOT = 'screened'
TRASH_ROOT    = 'trashed'


# 定义要审查/检索的地址
video_dir_dic={ # origin_dir: direction_dir
    # DONE "../../data/Code/VFHQ/data/test/": "../../data/screened/VFHQ_test/",                              # VFHQ (Benchmarking)
    # DONE "../../data/Code/TalkingHead-1KH/val_cropped_clips/": "../../data/screened/TalkingHead_test/",    # TalkingHead-1KH (Benchmarking)

    # DONE "../../data/Code/VFHQ/data/train/": "../../data/screened/VFHQ_train/",                            # VFHQ (Train)
    # DONE "../../data/Code/Voxceleb2/data/test/": "../../data/screened/Voxceleb2_test/",                    # Voxceleb2 (Test)
    # DONE "../../data/Code/TalkingHead-1KH/train_cropped_clips/": "../../data/screened/TalkingHead_train/", # TalkingHead-1KH (Train)
    # DONE "../../data/Code/Voxceleb2/data/train/dev/": "../../data/screened/Voxceleb2_train/",              # Voxceleb2 (Train)
    # DONE "../../data/Code/Cartoon/data/": "../../data/screened/Cartoon/",                                  # Cartoon (Train)
}
image_dir_dic={ # origin_dir: direction_dir
    # DONE "../../data/Code/WikiArt-portraits/data/": "../../data/screened/WikiArt/",    # WikiArt-portraits
    # DONE "../../data/Code/AAHQ/data/": "../../data/screened/AAHQ/",                    # AAHQ
    # DONE "../../data/Code/Danbooru/data/": "../../data/screened/Danbooru/",            # Danbooru
}

all_dir_dic = {**image_dir_dic, **video_dir_dic}


def check_dirs(ori_dirs, trash_root=TRASH_ROOT):
    for ori_dir in ori_dirs:
        if (not os.path.exists(ori_dir)) or (not os.path.isdir(ori_dir)):
            print(f"!ERROR: {ori_dir} is incorrect.")
        else:
            direction_dir = os.path.normpath(ori_dirs[ori_dir])
            if (not os.path.exists(direction_dir)):
                os.makedirs(direction_dir, exist_ok=True)
                print(f"-NOTICE: created {direction_dir}.")
            if (trash_root != None):
                trash_dir = direction_dir.replace(SCREENED_ROOT, TRASH_ROOT)
                if (not os.path.exists(trash_dir)):
                    os.makedirs(trash_dir, exist_ok=True)
                    print(f"-NOTICE: created {trash_dir}.")
            print(f"-NOTICE: [{ori_dir} -> {direction_dir}] exist and ready.")


def check_bbox_short_side(bbox, image_width, image_height):
    x1, y1, x2, y2 = bbox

    # 获取 bbox 的宽度和高度 并找到最短边
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    bbox_short_side = min(bbox_width, bbox_height)

    # 进行判断 1: bbox 短边是否小于图像最短边的指定比例
    if bbox_short_side < min(image_width, image_height) * MIN_FACE_BBOX_RATIO:
        return False
    # 进行判断 2: bbox 短边是否小于特定阈值
    if bbox_short_side < MIN_FACE_BBOX_PIXEL:
        return False
    return True


def images2video(images, output_path, **kwargs):
    fps = kwargs.get('fps', 30)
    video_format = kwargs.get('format', 'mp4')
    codec = kwargs.get('codec', 'libx264')
    quality = kwargs.get('quality')
    pixelformat = kwargs.get('pixelformat', 'yuv420p')
    image_mode = kwargs.get('image_mode', 'rgb')
    macro_block_size = kwargs.get('macro_block_size', 2)
    ffmpeg_params = ['-crf', str(kwargs.get('crf', 18))]

    # 生成临时文件路径(与最终文件在同一目录)
    file_name = os.path.basename(output_path)
    dir_path = os.path.dirname(output_path)
    tmp_path = os.path.join(dir_path, '0-tmp-'+file_name)

    try:
        writer = imageio.get_writer(
            tmp_path, fps=fps, format=video_format,
            codec=codec, quality=quality, ffmpeg_params=ffmpeg_params,
            pixelformat=pixelformat,
            macro_block_size=macro_block_size
        )

        for i in track(range(len(images)), description='Writing', transient=True):
            frame = images[i][..., ::-1] if image_mode.lower() == 'bgr' else images[i]
            writer.append_data(frame)
        writer.close()
        os.rename(tmp_path, output_path)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e


def split_and_shuffle(path_pair_list, n_parts):
    random.shuffle(path_pair_list)
    chunk_size = (len(path_pair_list) + n_parts - 1) // n_parts  # 向上取整
    result = [path_pair_list[i * chunk_size : (i + 1) * chunk_size] for i in range(n_parts)]
    return result


# N等分一个列表并保存到json文件
def split_and_save(path_pair_list, save_dir='./splits', n_splits=5):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    random.shuffle(path_pair_list)
    chunk_size = (len(path_pair_list)+n_splits-1) // n_splits
    for i in range(n_splits):
        chunk = path_pair_list[i*chunk_size:(i+1)*chunk_size]
        with open(os.path.join(save_dir, f'path_pairs_{i+1}.json'), 'w') as f:
            json.dump(chunk, f, indent=2)
        print(f"-SAVE: Split {i+1} with {len(chunk)} items saved.")


# 初始化一个列表[(ori_path, new_path),]以方便多进程分配
def init_path_pair_list(dir_dic, splited_file_path=None):
    path_pair_list = []

    use_splited_file = False
    if (splited_file_path != None) and (os.path.exists(splited_file_path)):
        use_splited_file = True
        splited_path_pair_list = json.load(open(splited_file_path, 'r'))
        splited_file_names = set([os.path.basename(os.path.normpath(ori_path)) for ori_path, _ in splited_path_pair_list])

    for ori_dir in dir_dic:
        new_dir = dir_dic[ori_dir]
        trash_dir = new_dir.replace(SCREENED_ROOT, TRASH_ROOT)

        # 使用集合运算剔除已经处理过的文件, 避免重复处理
        full_set = set(os.listdir(ori_dir))
        done_set = set(os.listdir(new_dir))
        trash_set = set(os.listdir(trash_dir))
        if use_splited_file:
            file_to_process = list(full_set.intersection(splited_file_names).difference(done_set).difference(trash_set))
            print(f'-NOTICE: [{ori_dir}] has {len(file_to_process)}/{len(full_set)} files to process (split file {splited_file_path}).')
        else:
            file_to_process = list(full_set.difference(done_set).difference(trash_set))
            print(f"-NOTICE: [{ori_dir}] has {len(file_to_process)}/{len(full_set)} files to process ({len(done_set)} done, {len(trash_set)} in trash).")
        path_pair_list.extend([(os.path.join(ori_dir, file_name), os.path.join(new_dir, file_name)) for file_name in file_to_process])
    return path_pair_list


# 检测人脸来筛选path_pair_list中文件
def screen_data(cropper_config, path_pair_list):

    cropper = TrainCropper(cropper_config)  # 一个函数实例定义一个cropper (主要用到.get_face_and_lmk_106)

    cnt = 0
    total = len(path_pair_list)
    for file_path, new_path in path_pair_list:
        try:
            # 加载图像/视频 -> rgb格式的frame列表
            frames_rgb = read_all_frames_rgb(file_path)
            num_of_frames_ori = len(frames_rgb)
            if num_of_frames_ori == 0:    #删除没有任何数据的文件
                os.remove(file_path)
                print(f'-DELETE: {file_path} has no frames.')
                continue

            # 逐个帧检查, 并保存合格帧的index, 用于之后生成新的图像/视频
            valid_frames_idx = []
            for idx, frame_rgb in enumerate(frames_rgb):
                face = cropper.get_face_and_lmk_106(frame_rgb, FACE_DET_THRESH)
                if face == None:
                    continue    # 没有检测到人脸置信度>0.3的帧就跳过

                if not check_bbox_short_side(face['bbox'], frame_rgb.shape[0], frame_rgb.shape[1]):
                    continue    # 检测到人脸置信度>0.3, 但是脸太小了, 也跳过

                valid_frames_idx.append(idx)

            # A) 如果全部帧都有合格的人脸: 直接复制文件
            if len(valid_frames_idx) == num_of_frames_ori:
                shutil.copy(file_path, new_path)
            # B) 如果所有帧都没有人脸: 把文件复制到额外的废弃文件夹
            elif len(valid_frames_idx) == 0:
                trash_path = new_path.replace(SCREENED_ROOT, TRASH_ROOT)
                shutil.copy(file_path, trash_path)
            # C) 如果部分帧有, 部分没有: 把原文件复制到额外的废弃文件夹 + 重新写一个文件
            else:
                frames_rgb = [frames_rgb[idx] for idx in valid_frames_idx]
                trash_path = new_path.replace(SCREENED_ROOT, TRASH_ROOT)
                file_format = os.path.splitext(new_path)[1].replace('.','')
                images2video(frames_rgb, output_path=new_path, format=file_format)
                shutil.copy(file_path, trash_path)
            cnt += 1

            if cnt % 50 == 0:
                print(f"-PROGRESS: processed [{cnt}/{total}] at {datetime.now().strftime("%y-%m-%d %H:%M:%S")}")

        except Exception as e:
            print(f"\n!ERROR: {file_path} - {e}")
            continue

    del cropper
    print(f'-NOTICE: process ended, current cnt is {cnt}.')
    return cnt


def main(splited_file_path):
    pool_size = 5
    print(f'-MAIN: Using pool size of {pool_size}.')

    # 检查原始文件夹+目标文件夹+垃圾文件夹是否已经准备好
    check_dirs(all_dir_dic, trash_root='../data_trash')

    # 生成全部的path_pair
    path_pair_list = init_path_pair_list(all_dir_dic, splited_file_path)
    print(f'-MAIN: found {len(path_pair_list)} files to be process.')

    # 设置全部cropper的参数
    cropper_config = TrainCropperConfig()
    # cropper_config.flag_force_cpu = True    #强制在CPU上运行, 便于多进程管理

    # 多个进程处理数据
    if pool_size > 1:
        # 划分path_pair_list为pool_size的n倍
        n_parts = max(pool_size*5, 50)
        partial_path_pair_list = split_and_shuffle(path_pair_list, n_parts)
        print(f'-MAIN: {len(path_pair_list)} files has been split into {len(partial_path_pair_list)} sublist.')

        start = timer()
        with mp.Manager() as manager:
            worker = partial(screen_data, cropper_config)
            with mp.Pool(processes=pool_size) as p:
                result = list(p.imap_unordered(worker, partial_path_pair_list))
            print(f'\n-MAIN: Elapsed time: {(timer() - start)}, processed {sum(result)}/{len(path_pair_list)}.')
    else:
        start = timer()
        result = screen_data(cropper_config, path_pair_list)
        print(f'\n-MAIN: Elapsed time: {(timer() - start)}, processed {result}/{len(path_pair_list)}.')


if __name__ == "__main__":
    try:
        msg = f"Processing data started."
        send_email(msg, subject='LivePortrait - Processing data begin')
        main(splited_file_path=None)
        msg = f"Processing data done."
        send_email(msg, subject='LivePortrait - Processing data end')

    except Exception as e:
        print(f"\n!ERROR: error {e}")
        msg = f"Error message: {e}"
        send_email(msg, subject='!ERROR - LivePortrait Processing data')
