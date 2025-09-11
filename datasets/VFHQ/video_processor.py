import os
import logging
from tqdm import tqdm
import multiprocessing as mp
from clip_meta import ClipMeta
from time import time as timer
from meta_parser import MetaParser
from moviepy.editor import VideoFileClip


META_DIR = "meta_info/"
VIDEO_DIR = "data/youtube_videos"
OUTPUT_DIR = "data/outputs/"


def ensure_directories_exist():
    dirs = [META_DIR, VIDEO_DIR, OUTPUT_DIR]
    for dir in dirs:
        os.makedirs(dir, exist_ok=True)


def init_meta_infos(video_num=-1):
    # 0.先加载指定数目的meta_files
    meta_files = [f for f in os.listdir(META_DIR) if f.endswith('.txt')][:video_num]

    # 1.只处理加载了的文件
    video_meta = []
    exist_cnt = 0
    not_exist_cnt = 0
    for meta_file in meta_files:
        meta_path = os.path.join(META_DIR, meta_file)
        meta_info = MetaParser.parse_clip_meta(meta_path)

        # Check if the video file exists.
        video_id = meta_info.video_id
        video_file = f'{VIDEO_DIR}/vid_{video_id}.mp4'
        if os.path.isfile(video_file):
            logging.info(f'File exists vid_{video_id}')
            exist_cnt += 1
            video_meta.append(meta_info)
        else:
            logging.info(f'File not exists vid_{video_id}')
            not_exist_cnt += 1

    total_ids = len(video_meta) + not_exist_cnt
    print(f'Total videos: {total_ids}, not existed: {not_exist_cnt}, exist: {exist_cnt}')

    return video_meta, exist_cnt


class VideoProcessor:
    @staticmethod
    def crop_video(clip_meta: ClipMeta):

        video_file = f'{VIDEO_DIR}/vid_{clip_meta.video_id}.mp4'
        
        safe_video_id = 'anjie' + \
            clip_meta.video_id[1:] if clip_meta.video_id.startswith(
                "-") else clip_meta.video_id

        final_output_file = os.path.join(
            OUTPUT_DIR, f"{clip_meta.video_id}_{clip_meta.pid}.mp4")

        if os.path.exists(final_output_file):
            logging.info(
                f"File {final_output_file} already exists. Skipping processing.")
            return True

        if not video_file:
            logging.info(f"No video file provided for {
                         clip_meta.video_id}_{clip_meta.pid}.")
            return False

        try:
            clip = VideoFileClip(video_file)
            trimmed_clip = clip.subclip(clip_meta.start_t, clip_meta.end_t)
            cropped_clip = trimmed_clip.crop(
                x1=clip_meta.x0, y1=clip_meta.y0, x2=clip_meta.x1, y2=clip_meta.y1)

            output_file = os.path.join(
                OUTPUT_DIR, f"{safe_video_id}_{clip_meta.pid}.mp4")
            cropped_clip.write_videofile(
                output_file, codec="libx264", preset="ultrafast", logger=None)
            clip.close()

            os.rename(output_file, final_output_file)
            logging.info(f"Video processed and saved as {final_output_file}")
            return True
        
        except Exception as e:
            print(f'{video_file} cropped failed, error: {e}')
            return False


def main(video_num=-1):
    ensure_directories_exist()

    # Set up processing pool.
    pool_size = 12
    print(f'Using pool size of {pool_size}.')

    # Get video meta infos that need to be cropped.
    video_meta, exist_cnt = init_meta_infos(video_num)

    # Download videos.
    start = timer()
    # downloader = partial(VideoProcessor.crop_video)
    with mp.Pool(processes=pool_size) as p:
        _ = list(tqdm(p.imap_unordered(VideoProcessor.crop_video, video_meta), total=len(video_meta)))
    print('Elapsed time: %.2f' % (timer() - start))



if __name__ == '__main__':

    video_num = -1

    main(video_num)
