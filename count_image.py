import os

# 把这里改成你的文件夹路径
folder_path = "datasets/diverseWeather/daytime_clear/VOC2007/big-JPEGImages"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}

def count_images(folder):
    count = 0
    for root, dirs, files in os.walk(folder):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in IMAGE_EXTS:
                count += 1
    return count

if __name__ == "__main__":
    if not os.path.isdir(folder_path):
        print(f"错误：文件夹不存在 -> {folder_path}")
    else:
        total = count_images(folder_path)
        print(f"文件夹 {folder_path} 中的图片数量为: {total}")