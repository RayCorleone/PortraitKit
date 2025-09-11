"""检查已经剪裁的视频是否完整, 删除不完整/破损的视频 (大概16个/s)"""
import os
import re
import ffmpeg
from pathlib import Path
import multiprocessing as mp
from functools import partial
from time import time as timer


def parse_frame_count_from_filename(filename):
    """从文件名中提取 S(start frame)和 E(end frame),并计算帧数"""
    match = re.search(r'_S(\d+)_E(\d+)', filename)
    if match:
        start = int(match.group(1))
        end = int(match.group(2))
        return end - start + 1
    return None  # 如果找不到就返回 None


def is_video_valid_croped(output_dir, invalid_list, mp4_file):
    file_name = mp4_file.name
    path = os.path.join(output_dir, file_name)

    try:
        probe = ffmpeg.probe(path)
        video_streams = [s for s in probe['streams'] if s['codec_type'] == 'video']
        if not video_streams:
            print(f"\rNot Video Stream: {file_name:<40}", end='')
            invalid_list.append(file_name)
            return False
        
        v_stream = video_streams[0]
        duration = float(v_stream.get('duration', 0) or probe.get('format', {}).get('duration', 0))
        frame_rate_str = v_stream.get('r_frame_rate', '0/1')
        num, den = map(int, frame_rate_str.split('/'))
        fps = num / den if den != 0 else 0
        estimated_frames = duration * fps
        
        # 检查估计的帧数和实际帧数是否一致
        expected_frames = parse_frame_count_from_filename(file_name)
        if expected_frames == None:
            print(f"\rName not valid: {file_name:<40}", end='')
            invalid_list.append(file_name)
            return False
        if abs(estimated_frames-expected_frames)>=1:
            print(f"\rFrames not match: [{estimated_frames}/{expected_frames}] {file_name:<40}", end='')
            invalid_list.append(file_name)
            return False
        return True
    
    except Exception as e:
        print(f"\n[INVALID] {file_name} - ffprobe failed: {e}")
        invalid_list.append(file_name)
        return False


def delete_invalid_videos(folder, invalid_videos):
    deleted = 0
    for filename in invalid_videos:
        full_path = os.path.join(folder, filename)
        try:
            if os.path.exists(full_path):
                os.remove(full_path)
                print(f"\rDeleted: {full_path}", end='')
                deleted += 1
            else:
                print(f"\n!File not found: {full_path}")
        except Exception as e:
            print(f"\n!Failed to delete {full_path}: {e}")
    
    print(f"\nDONE: Deleted {deleted}/{len(invalid_videos)} files.")


def main(folder):
    # Set up processing pool.
    pool_size = 8
    print(f'Using pool size of {pool_size}.')
    
    # Get video ids that need to be checked.
    mp4_list = sorted(Path(folder).glob("*.mp4"))
    total = len(mp4_list)
    print(f"Found {total} videos to check.")

    # Process videos.
    start = timer()
    with mp.Manager() as manager:
        invalid_list = manager.list()
        checker = partial(is_video_valid_croped, folder, invalid_list)
        with mp.Pool(processes=pool_size) as p:
            result = list(p.imap_unordered(checker, mp4_list))
        print(f'\nElapsed time: {(timer() - start)}, valid {sum(result)}/{total}, invalid {len(invalid_list)}/{total}.')

        # Save to a txt file
        txt_file = f"invalid-{folder.replace('./','').replace('/','_')}.txt"
        with open(txt_file, "w") as f:
            for filename in invalid_list:
                f.write(str(filename) + "\n")
            print(f"Saved {len(invalid_list)} invalid filenames to {txt_file}")

        # Deleted invalid videos or save it to a file
        if len(invalid_list)>0:
            choice = "Y" #input("Please check the files, delete them? [Y/n]: ")
            if choice == 'Y':
                delete_invalid_videos(folder, invalid_list)
            else:
                print(f"Deletion not confirmed. Saved {len(invalid_list)} invalid video's filenames to {txt_file}.")


if __name__ == "__main__":
    dataset = 'train'

    folder = f"{dataset}/cropped_clips"
    main(folder)
