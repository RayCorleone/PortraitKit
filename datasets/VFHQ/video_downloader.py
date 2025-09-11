import os
import time
import random
import logging
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
from pytubefix import YouTube
from time import time as timer
from meta_parser import MetaParser


EXIST   = 1
SUCCEED = 2
FAILED  = 3
META_DIR = "meta_info/"
VIDEO_DIR = "data/youtube_videos"
OUTPUT_DIR = "data/outputs/"
VIDEO_EXTENSIONS = [".mp4", ".webm", ".mkv"]


def ensure_directories_exist():
    dirs = [META_DIR, VIDEO_DIR, OUTPUT_DIR]
    for dir in dirs:
        os.makedirs(dir, exist_ok=True)


def idel(status):
    if status == SUCCEED:
        idel_time = random.uniform(10, 15)
        time.sleep(idel_time)
    elif status == FAILED:
        idel_time = random.uniform(2, 5)
        time.sleep(idel_time)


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


def init_video_list(video_num=-1):
    # 0.先加载指定数目的meta_files
    meta_files = [f for f in os.listdir(META_DIR) if f.endswith('.txt')][:video_num]

    # 1.只处理加载了的文件
    video_ids = []
    exist_cnt = 0
    for meta_file in meta_files:
        meta_path = os.path.join(META_DIR, meta_file)
        meta_info = MetaParser.parse_clip_meta(meta_path)
        video_id = meta_info.video_id

        # Check if the video file already exists.
        if os.path.isfile(f'{VIDEO_DIR}/vid_{video_id}.mp4'):
            logging.info(f'File exists vid_{video_id}')
            exist_cnt += 1
        else:
            video_ids.append(video_id)

    total_ids = len(video_ids) + exist_cnt
    print(f'Total videos: {total_ids}, already downloaded: {exist_cnt}')
    random.shuffle(video_ids)

    return video_ids, total_ids, exist_cnt

def download_video_with_proxy(working_proxies, must_use_proxy, video_id):
    final_path = os.path.join(VIDEO_DIR, f'vid_{video_id}.mp4')
    temp_path  = os.path.join(VIDEO_DIR, f'vid_{video_id}.part')

    # 如果 mp4 存在，且没有 .part 文件，说明确实已下载完
    if os.path.isfile(final_path) and (not os.path.isfile(temp_path)):
        status = EXIST
        return True
    
    # 如果 mp4 不存在，但有 .part 文件，说明下载中断了 -> 删除部分文件
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Set up proxy
    proxy = get_random_proxy(working_proxies)
    proxies = {"http": proxy} if proxy else None
    if (proxies == None) and (must_use_proxy):
        return False

    try:
        # Download the highest quality mp4 stream.
        yt = YouTube('https://www.youtube.com/watch?v=%s' % (video_id), proxies=proxies)
        stream = yt.streams.filter(subtype='mp4', only_video=True, adaptive=True).order_by('resolution').desc().first()
        if stream is None:
            stream = yt.streams.filter(subtype='mp4').order_by('resolution').desc().first()
        stream.download(output_path=VIDEO_DIR, filename=f"vid_{video_id}.part")

        # Rename the part file to final file
        os.rename(temp_path, final_path)

        status = SUCCEED
        print(f'\rDownloaded {video_id} to {final_path}', end='')
    except Exception as e:
        status = FAILED
        print(f'Failed to download {video_id}: {e}')
        if 'bot' in str(e).lower():
            try:
                if proxy and (proxy in working_proxies):
                    working_proxies.remove(proxy)
                    print(f'removed proxy {proxy} from working proxies list ({len(working_proxies)} left).')
            except:
                pass
    
    idel(status)
    return True if status != FAILED else False


def main(proxy_file_path, must_use_proxy=False, video_num=-1):
    ensure_directories_exist()

    # Set up processing pool.
    pool_size = 8
    print(f'Using pool size of {pool_size}.')

    # Get video ids that need to be downloaded.
    video_ids, total_ids, exist_cnt = init_video_list(video_num)

    # Download videos.
    start = timer()
    proxies_cnt = 0
    with mp.Manager() as manager:
        working_proxies = manager.list(init_working_proxies(proxy_file_path))

        # Download videos with proxy
        downloader = partial(download_video_with_proxy, working_proxies, must_use_proxy)
        with mp.Pool(processes=pool_size) as p:
            result = list(tqdm(p.imap_unordered(downloader, video_ids), total=len(video_ids)))
        
        proxies_cnt = len(working_proxies)
        print(f'\nElapsed time: {(timer() - start)}, downloaded {sum(result)+exist_cnt}/{total_ids}.')
    
    return sum(result)+exist_cnt, proxies_cnt


if __name__ == '__main__':

    video_num = -1
    must_use_proxy = True
    proxy_file_path = 'working_proxies.txt'

    early_out_cnt = 0
    pre_downloaded = 0
    extra_sleep_cnt = 0
    extra_sleep_times = [1.5, 1, 0.5]   # hour

    while True:
        
        cur_downloaded, proxies_cnt = main(proxy_file_path, must_use_proxy, video_num)
        
        # 1.没有剩余的可用ip, 且本次有更新 -> 必须睡眠3小时
        if (proxies_cnt <= 0) and (cur_downloaded > pre_downloaded):
            print("...Sleep for 3h...")
            early_out_cnt = 0
            extra_sleep_cnt = 0
            time.sleep(3*60*60)

        # 2.没有剩余的可用ip, 本次也没更新 -> 可能还没解除限制, 再睡一会儿
        elif (proxies_cnt <= 0) and (cur_downloaded <= pre_downloaded):
            extra_sleep_time = extra_sleep_times[extra_sleep_cnt]*60*60
            print(f"...Sleep for another {extra_sleep_times[extra_sleep_cnt]}h...")
            time.sleep(extra_sleep_time)
            extra_sleep_cnt += 1
        
        # 3.有剩余的可用ip -> 再尝试一次
        early_out_cnt += 1
        if early_out_cnt >=2:
            break

        pre_downloaded = cur_downloaded
