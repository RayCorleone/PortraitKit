import os
import shutil
from pathlib import Path

# 原始根目录
src_root = Path("data/train/dev/mp4")

# 目标目录
del_empty_dir = True
dst_dir = Path("data/train/dev")
dst_dir.mkdir(parents=True, exist_ok=True)

# 遍历所有 id 目录
for id_dir in src_root.iterdir():
    if id_dir.is_dir():
        id_name = id_dir.name
        for video_index_dir in id_dir.iterdir():

            if video_index_dir.is_dir():
                video_index = video_index_dir.name
                for mp4_file in video_index_dir.glob("*.mp4"):
                    # 取得编号（如 00097.mp4）
                    number = mp4_file.stem
                    # 构造新文件名：id号_视频index_编号.mp4
                    new_name = f"{id_name}_{video_index}_{number}.mp4"
                    new_path = dst_dir / new_name
                    # 移动文件
                    shutil.move(str(mp4_file), str(new_path))
                
                # 如果移动文件后该目录为空，则删除
                if del_empty_dir and not any(video_index_dir.iterdir()):
                    video_index_dir.rmdir()

            if video_index_dir.is_file() and video_index_dir.suffix == ".mp4":
                new_name = f"{id_name}_{video_index_dir.name}"
                new_path = dst_dir / new_name
                shutil.move(str(video_index_dir), str(new_path))
            
        # 如果移动文件后该目录为空，则删除
        if del_empty_dir and not any(id_dir.iterdir()):
            id_dir.rmdir()
        
        print(f"\r-Done: {id_dir.name}, deleted", end='')

# 如果移动文件后该目录为空，则删除
if del_empty_dir and not any(src_root.iterdir()):
    src_root.rmdir()

print(f"\nALL DONE AND MOVE TO {dst_dir}")