import os
import random
import shutil
from pathlib import Path

# 原始数据集路径
src_dir = Path("your_dataset")
# 新数据集路径
dst_dir = Path("your_new_dataset")

# 支持的图片格式
img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 递归获取所有图片
all_images = [p for p in src_dir.rglob("*") if p.suffix.lower() in img_exts]

# 抽取 1/4
sample_size = len(all_images) // 4
sampled_images = random.sample(all_images, sample_size)

# 创建目标目录
dst_dir.mkdir(parents=True, exist_ok=True)

# 复制图片，并尽量保留相对目录结构
for img_path in sampled_images:
    relative_path = img_path.relative_to(src_dir)
    target_path = dst_dir / relative_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, target_path)

print(f"原图总数: {len(all_images)}")
print(f"抽取数量: {sample_size}")
print(f"已复制到: {dst_dir}")