import os
import random
import shutil
from pathlib import Path

# ====== 配置区域 ======
SOURCE_DIR = r"/path/to/your/image_dataset"   # 原始图片目录
TARGET_DIR = r"/path/to/your/output_folder"   # 新文件夹目录
SAMPLE_SIZE = 1000

# 支持的图片扩展名
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}
# =====================


def collect_images(source_dir: Path):
    """递归收集目录下所有图片文件"""
    image_files = []
    for file_path in source_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(file_path)
    return image_files


def main():
    source_dir = Path(SOURCE_DIR)
    target_dir = Path(TARGET_DIR)

    if not source_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")

    target_dir.mkdir(parents=True, exist_ok=True)

    all_images = collect_images(source_dir)
    total_images = len(all_images)

    if total_images == 0:
        raise ValueError("源目录中没有找到图片文件。")

    if total_images < SAMPLE_SIZE:
        raise ValueError(
            f"图片总数不足 {SAMPLE_SIZE} 张，当前只有 {total_images} 张。"
        )

    sampled_images = random.sample(all_images, SAMPLE_SIZE)

    for img_path in sampled_images:
        dst_path = target_dir / img_path.name

        # 如果目标文件夹中存在同名文件，自动重命名避免覆盖
        if dst_path.exists():
            stem = img_path.stem
            suffix = img_path.suffix
            counter = 1
            while True:
                new_name = f"{stem}_{counter}{suffix}"
                new_dst_path = target_dir / new_name
                if not new_dst_path.exists():
                    dst_path = new_dst_path
                    break
                counter += 1

        shutil.copy2(img_path, dst_path)

    print(f"共找到图片: {total_images} 张")
    print(f"成功随机采样: {SAMPLE_SIZE} 张")
    print(f"已复制到目录: {target_dir}")


if __name__ == "__main__":
    main()