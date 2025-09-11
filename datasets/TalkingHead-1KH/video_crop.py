import multiprocessing as mp
import os
from functools import partial
from time import time as timer

import ffmpeg
from tqdm import tqdm


def get_h_w(filepath):
    probe = ffmpeg.probe(filepath)
    video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)
    height = int(video_stream['height'])
    width = int(video_stream['width'])
    return height, width


def trim_and_crop(input_dir, output_dir, clip_params, GPU=True):
    video_name, H, W, S, E, L, T, R, B = clip_params
    H, W, S, E, L, T, R, B = int(H), int(W), int(S), int(E), int(L), int(T), int(R), int(B)
    output_filename = '{}_S{}_E{}_L{}_T{}_R{}_B{}.mp4'.format(video_name, S, E, L, T, R, B)
    tmp_filename = '{}_S{}_E{}_L{}_T{}_R{}_B{}.mp4.tmp'.format(video_name, S, E, L, T, R, B)
    output_filepath = os.path.join(output_dir, output_filename)
    tmp_filepath = os.path.join(output_dir, tmp_filename)
    if os.path.exists(output_filepath):
        # print('Output file %s exists, skipping' % (output_filepath))
        return

    input_filepath = os.path.join(input_dir, video_name + '.mp4')
    if not os.path.exists(input_filepath):
        print('Input file %s does not exist, skipping' % (input_filepath))
        return

    h, w = get_h_w(input_filepath)
    t = int(T / H * h)
    b = int(B / H * h)
    l = int(L / W * w)
    r = int(R / W * w)

    stream = ffmpeg.input(input_filepath) if not GPU else ffmpeg.input(input_filepath)
    stream = ffmpeg.trim(stream, start_frame=S, end_frame=E+1)
    stream = ffmpeg.filter(stream, 'setpts', 'PTS-STARTPTS')
    stream = ffmpeg.crop(stream, l, t, r-l, b-t)
    stream = ffmpeg.output(stream, tmp_filepath, format='mp4') if not GPU else ffmpeg.output(stream, tmp_filepath, vcodec='libx264', format='mp4')
    stream = stream.global_args('-loglevel', 'error')
    try:
        ffmpeg.run(stream, overwrite_output=True)
        os.rename(tmp_filepath, output_filepath)
    except Exception as e:
        print(f"FFmpeg error for {output_filename}: {e}")
        if os.path.exists(tmp_filepath):
            os.remove(tmp_filepath)


def main(input_dir, output_dir, clip_info_file, skip_clips_file=''):
    pool_size = 12
    print('Using pool size of %d' % (pool_size))

    # 如果有跳过文件的话, 就再处理一下读取需要跳过的视频
    skip_cnt = 0
    skip_clips = []
    if skip_clips_file != '' and os.path.exists(skip_clips_file):
        with open(skip_clips_file) as fin:
            for line in fin:
                video_name = line.strip().strip().split('/')[-1].split('.')[0]
                skip_clips.append(video_name)
    
    # Read list of videos.
    clip_info = []
    with open(clip_info_file) as fin:
        for line in fin:
            clip_params = line.strip().strip().split(',')
            video_name = clip_params[0]
            
            # Check is original video file exist
            input_filepath = os.path.join(input_dir, video_name + '.mp4')
            if os.path.exists(input_filepath):

                # Check do we need to skip this input
                if video_name in skip_clips:
                    skip_cnt += 1
                else:
                    clip_info.append(clip_params)
    print(f"Total number of {len(clip_info)} videos need to crop and trim (after skiped {skip_cnt} videos).")

    # Create output folder.
    os.makedirs(output_dir, exist_ok=True)

    # Download videos.
    start = timer()
    downloader = partial(trim_and_crop, input_dir, output_dir)
    with mp.Pool(processes=pool_size) as p:
        _ = list(tqdm(p.imap_unordered(downloader, clip_info), total=len(clip_info)))
    print('Elapsed time: %.2f' % (timer() - start))


if __name__ == '__main__':
    dataset = 'train'

    skip_clips_file = ""
    clip_info_file = f'./data_list/{dataset}_video_tubes.txt'

    input_dir = f'{dataset}/1min_clips'
    output_dir = f'{dataset}/cropped_clips'

    main(input_dir, output_dir, clip_info_file, skip_clips_file)
