import os
import subprocess
from pathlib import Path
from time import time as timer
import multiprocessing as mp
from functools import partial


def split_video(output_dir, segment_time, mp4_file):
    base_name = mp4_file.stem
    output_template = output_dir / f"{base_name}_%04d.mp4"
    first_segment = output_dir / f"{base_name}_0000.mp4"

    if first_segment.exists():
        print(f"\r[✓] Skipping {mp4_file.name} (already segmented)", end='')
        return True

    try:
        print(f"\r[▶] Processing: {mp4_file.name} {" ":<20}", end='')
        cmd = [
            "ffmpeg",
            "-i", str(mp4_file),
            "-c", "copy",
            "-map", "0",
            "-segment_time", segment_time,
            "-f", "segment",
            "-reset_timestamps", "1",
            str(output_template)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        return True
    
    except Exception as e:
        print(f"\nFail to process {mp4_file.name}: {e}")
        return False


def main(input_dir, output_dir):
    # Set up processing pool.
    pool_size = 8
    print(f'Using pool size of {pool_size}.')
    
    # Get video ids that need to be split
    mp4_list = sorted(Path(input_dir).glob("*.mp4"))
    total = len(mp4_list)
    print(f"Found {total} videos to process.")

    # Create output folder.
    os.makedirs(output_dir, exist_ok=True)

    # Process videos.
    start = timer()
    spliter = partial(split_video, Path(output_dir), "00:01:00")
    with mp.Pool(processes=pool_size) as p:
        result = list(p.imap_unordered(spliter, mp4_list))
    print(f'\nElapsed time: {(timer() - start)}, splited {sum(result)}/{total}.')


if __name__ == "__main__":
    dataset = 'train'

    input_dir = f"{dataset}/raw_videos"
    output_dir = f"{dataset}/1min_clips"
    
    main(input_dir, output_dir)
