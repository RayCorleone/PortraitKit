"""检查video_ids下的视频是否还可用, 输出不可用(失效/违规/限制)的id列表"""
import os

from tqdm import tqdm
import multiprocessing as mp
from functools import partial
from pytubefix import YouTube
from time import time as timer
from utils import *


def check_video_with_proxy(output_dir, working_proxies, video_id):
    final_path = os.path.join(output_dir, f'{video_id}.mp4')
    temp_path  = os.path.join(output_dir, f'{video_id}.part')

    # 如果 mp4 存在，且没有 .part 文件，说明确实已下载完
    if os.path.isfile(final_path) and (not os.path.isfile(temp_path)):
        return ''
    
    # 如果 mp4 不存在，但有 .part 文件，说明下载中断了 -> 删除部分文件
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Set up proxy
    proxy = get_random_proxy(working_proxies)
    proxies = {"http": proxy} if proxy else None

    try:
        yt = YouTube('https://www.youtube.com/watch?v=%s' % (video_id), proxies=proxies)
        yt.streams.filter(subtype='mp4').first()
    except Exception as e:
        if ("unavailable" in str(e)) or ("login" in str(e)) or ("restricted" in str(e)) or ("violating" in str(e)):
            return video_id
        else:
            return ''


def delete_invalid_from_file(video_ids_path, invalid_ids_path, checked_ids_path):
    
    with open(video_ids_path, 'r') as f:
        video_ids = set(line.strip() for line in f)

    with open(invalid_ids_path, 'r') as f:
        invalid_ids = set(line.strip() for line in f)

    valid_video_ids = video_ids - invalid_ids

    with open(checked_ids_path, 'w') as f:
        for vid in sorted(valid_video_ids):
            f.write(f"{vid}\n")

    print(f"The final total number for valid video: {len(valid_video_ids)}, save to {checked_ids_path}")


def main_check(video_ids_path, output_dir, proxy_file_path, save_checked_to_path=''):
    # Set up processing pool.
    pool_size = 8
    print(f'Using pool size of {pool_size}.')
    
    # Get video ids that need to be downloaded.
    video_ids, total_ids, exist_cnt = init_video_list(video_ids_path, output_dir)

    # Download videos.
    start = timer()
    with mp.Manager() as manager:
        working_proxies = manager.list(init_working_proxies(proxy_file_path))

        # Download videos with proxy
        downloader = partial(check_video_with_proxy, output_dir, working_proxies)
        with mp.Pool(processes=pool_size) as p:
            result = list(tqdm(p.imap_unordered(downloader, video_ids), total=len(video_ids)))
            print(f'\nElapsed time: {(timer() - start)}, downloaded {len(result)+exist_cnt}/{total_ids}.')

            # Save to a txt file
            invalid_cnt = 0
            invalid_ids_path = video_ids_path.replace(".txt","_invalid.txt")
            with open(invalid_ids_path, "w") as f:
                for filename in result:
                    if (filename != '') and (filename != None):
                        f.write(str(filename) + "\n")
                        invalid_cnt += 1
                print(f"Saved {invalid_cnt} invalid filenames to {invalid_ids_path}")
    
    # Save checked result to file if appliable
    if save_checked_to_path != '':
        delete_invalid_from_file(video_ids_path, invalid_ids_path, save_checked_to_path)


if __name__ == '__main__':
    dataset = 'val'

    output_dir = f'{dataset}/raw_videos'
    proxy_file_path = 'working_proxies.txt'
    video_ids_path   = f'./data_list/{dataset}_video_ids.txt'
    save_checked_to_path = f'data_list/{dataset}_video_ids_checked.txt'

    main_check(video_ids_path, output_dir, proxy_file_path, save_checked_to_path)
