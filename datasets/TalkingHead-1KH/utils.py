import os
import time
import random
import logging

EXIST   = 1
SUCCEED = 2
FAILED  = 3


# 遍历train/raw_videosm目录下的所有文件, 并将文件名写入到train_video_ids.txt
def export_video_ids(output_dir, video_ids_path):
    video_ids = []
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            if file.endswith('.mp4'):
                video_id = file.split('.')[0]
                video_ids.append(video_id)
    with open(video_ids_path, 'w') as fout:
        for video_id in video_ids:
            fout.write(f'{video_id}\n')
    print(f'Exported {len(video_ids)} video ids to {video_ids_path}.')


def idel(status):
    if status == SUCCEED:
        idel_time = random.uniform(10, 15)
        time.sleep(idel_time)
    elif status == FAILED:
        idel_time = random.uniform(2, 5)
        time.sleep(idel_time)


def init_video_list(video_ids_path, output_dir):
    # 1.从train_video_ids_downloaded.txt中, 读取已经下载的video_id
    video_ids_downloaded = []
    if os.path.isfile('train_video_ids_downloaded.txt'):
        with open('train_video_ids_downloaded.txt') as fin:
            for line in fin:
                video_id = line.strip()
                video_ids_downloaded.append(video_id)

    # 2.Read list of videos.
    video_ids = []
    exist_cnt = 0
    with open(video_ids_path) as fin:
        for line in fin:
            video_id = line.strip()
            # Check if the video file already exists.
            if os.path.isfile(f'{output_dir}/{video_id}.mp4'):
                logging.info(f'File exists {video_id}')
                video_ids_downloaded.append(video_id)
                exist_cnt += 1
            # Check if the video_id already downloaded elsewhere.
            elif video_id in video_ids_downloaded:
                logging.info(f'File already downloaded {video_id}')
                exist_cnt += 1
            else:
                video_ids.append(video_id)
    total_ids = len(video_ids) + exist_cnt
    print(f'Total videos: {total_ids}, already downloaded: {exist_cnt}')
    random.shuffle(video_ids)

    return video_ids, total_ids, exist_cnt


def init_working_proxies(file_path="working_proxies.txt"):
    # load working proxies from a file to a list
    working_proxies = []
    try:
        with open(file_path, "r") as f:
            working_proxies = [line.strip() for line in f.readlines()]
        print(f"Loaded {len(working_proxies)} proxies from file.")
    except:
        print("No working proxies found.")
    return working_proxies


def get_random_proxy(working_proxies):
    if working_proxies:
        return random.choice(working_proxies)
    else:
        return None