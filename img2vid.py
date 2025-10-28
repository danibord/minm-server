import os
import subprocess
import sys
from pathlib import Path
import math

def create_video_from_folder(folder, width, height, frame_rate=30, idx=0):
    p = Path(folder)
    images = [f for f in p.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    images.sort(key=lambda f: f.stat().st_mtime)
    if not images:
        raise RuntimeError(f"No images found in folder {folder}")

    temp_txt = f"filelist_{os.path.basename(folder)}_{idx}.txt"
    with open(temp_txt, "w") as f:
        for img in images:
            f.write(f"file '{img.resolve()}'\n")
            f.write(f"duration {1/frame_rate}\n")
        f.write(f"file '{images[-1].resolve()}'\n")  # повтор последнего кадра

    output_video = f"temp_{os.path.basename(folder)}_{idx}.mp4"
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", temp_txt,
        "-vsync", "vfr",
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
        "-pix_fmt", "yuv420p", output_video
    ]
    print(f"Создаем видео из папки: {folder} (индекс {idx})")
    subprocess.run(cmd, check=True)
    os.remove(temp_txt)
    return output_video

def main(folders, width=320, height=240):
    n = len(folders)
    if n == 0:
        print("Ошибка: нужно передать хотя бы 1 папку.")
        sys.exit(1)

    frame_rate = 30
    output_name = "output_grid.mp4"

    temp_videos = []
    for idx, folder in enumerate(folders):
        video = create_video_from_folder(folder, width, height, frame_rate, idx)
        temp_videos.append(video)

    cmd = ["ffmpeg", "-y"]
    for video in temp_videos:
        cmd += ["-i", video]

    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    layout = "|".join(
        f"{(i % cols)*width}_{(i // cols)*height}" for i in range(n)
    )

    filter_complex = f"xstack=inputs={n}:layout={layout}:fill=black[v]"

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-r", str(frame_rate),
        "-pix_fmt", "yuv420p",
        output_name
    ]

    print("Создаем сетку из видео с помощью FFmpeg...")
    subprocess.run(cmd, check=True)

    # Удаляем временные видео
    for video in temp_videos:
        if os.path.exists(video):
            os.remove(video)

    print("Готово! Видео сохранено как", output_name)

if __name__ == "__main__":
    args = sys.argv[1:]
    width, height = 320, 240

    if len(args) >= 2 and args[-2].isdigit() and args[-1].isdigit():
        width = int(args[-2])
        height = int(args[-1])
        folders_args = args[:-2]
    else:
        folders_args = args

    main(folders_args, width, height)
