import os
import time
import random
import logging
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
from pytubefix import YouTube
from time import time as timer
from utils import *


def download_video_with_proxy(output_dir, working_proxies, must_use_proxy, video_id):
    final_path = os.path.join(output_dir, f'{video_id}.mp4')
    temp_path  = os.path.join(output_dir, f'{video_id}.part')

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
        stream = yt.streams.filter(subtype='mp4', only_video=True, adaptive=True).first()
        if stream is None:
            stream = yt.streams.filter(subtype='mp4').first()
        stream.download(output_path=output_dir, filename=video_id + '.part')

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


def main(video_ids_path, output_dir, proxy_file_path, must_use_proxy=False):
    # Set up processing pool.
    pool_size = 8
    print(f'Using pool size of {pool_size}.')
    
    # Get video ids that need to be downloaded.
    video_ids, total_ids, exist_cnt = init_video_list(video_ids_path, output_dir)

    # Create output folder.
    os.makedirs(output_dir, exist_ok=True)

    # Download videos.
    start = timer()
    with mp.Manager() as manager:
        working_proxies = manager.list(init_working_proxies(proxy_file_path))

        # Download videos with proxy
        downloader = partial(download_video_with_proxy, output_dir, working_proxies, must_use_proxy)
        with mp.Pool(processes=pool_size) as p:
            result = list(tqdm(p.imap_unordered(downloader, video_ids), total=len(video_ids)))
    
        print(f'\nElapsed time: {(timer() - start)}, downloaded {sum(result)+exist_cnt}/{total_ids}.')


if __name__ == '__main__':
    dataset = 'val'

    output_dir = f'{dataset}/raw_videos'
    proxy_file_path = 'working_proxies.txt'
    must_use_proxy = True
    video_ids_path   = f'./data_list/{dataset}_video_ids.txt'
    save_checked_to_path = f'data_list/{dataset}_video_ids_checked.txt'

    # main_check(video_ids_path, output_dir, proxy_file_path, save_checked_to_path)
    main(video_ids_path, output_dir, proxy_file_path, must_use_proxy)
