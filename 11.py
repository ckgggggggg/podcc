import random
from pathlib import Path

# ======== 配置区域 ========
IMAGE_DIR = r"/path/to/your/image_folder"   # 图片文件夹
OUTPUT_DIR = r"/path/to/output_txt"         # train.txt 和 test.txt 输出目录
TRAIN_RATIO = 0.7                           # 训练集比例
RANDOM_SEED = 42                            # 随机种子，保证可复现
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# =========================


def get_image_files(image_dir: Path):
    """递归读取所有图片文件"""
    image_files = []
    for file_path in image_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(file_path)
    return image_files


def write_txt(file_path: Path, items):
    """将名称写入 txt，每行一个"""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")


def main():
    image_dir = Path(IMAGE_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not image_dir.exists():
        raise FileNotFoundError(f"图片文件夹不存在: {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(image_dir)

    if not image_files:
        raise ValueError("未找到任何图片文件，请检查路径和扩展名配置。")

    # 取文件名，不带扩展名
    image_names = [img.stem for img in image_files]

    # 随机打乱
    random.seed(RANDOM_SEED)
    random.shuffle(image_names)

    # 按 7:3 划分
    train_count = int(len(image_names) * TRAIN_RATIO)
    train_names = image_names[:train_count]
    test_names = image_names[train_count:]

    # 写入文件
    train_txt = output_dir / "train.txt"
    test_txt = output_dir / "test.txt"

    write_txt(train_txt, train_names)
    write_txt(test_txt, test_names)

    print(f"图片总数: {len(image_names)}")
    print(f"train 数量: {len(train_names)}")
    print(f"test 数量: {len(test_names)}")
    print(f"已生成: {train_txt}")
    print(f"已生成: {test_txt}")


if __name__ == "__main__":
    main()