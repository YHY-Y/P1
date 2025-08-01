import os
import cv2
import numpy as np
from tqdm import tqdm

source_base_dir = r"D:\data_5_5_5888_split"
target_base_dir = r"D:\data_5_5_5888_blur_strong\images"

sub_dirs = ["train/noise", "val/noise"]

blur_applied_list_file = os.path.join(target_base_dir, "blur_applied_list.txt")

def apply_gaussian_blur(image, kernel_size=(7,7), sigma=2):
    blurred_image = cv2.GaussianBlur(image, kernel_size, sigma)
    return blurred_image

blur_applied_files = []

for sub_dir in sub_dirs:
    source_path = os.path.join(source_base_dir, sub_dir)
    target_path = os.path.join(target_base_dir, sub_dir)

    os.makedirs(target_path, exist_ok=True)

    image_files = [f for f in os.listdir(source_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"Processing {sub_dir}: {len(image_files)} images will have **strong Gaussian Blur**.")

    for img_name in tqdm(image_files, desc=f"Processing {sub_dir}"):
        img_path = os.path.join(source_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Warning: {img_path} is not a valid image.")
            continue

        blurred_img = apply_gaussian_blur(img, kernel_size=(7,7), sigma=2)

        save_path = os.path.join(target_path, img_name)  
        cv2.imwrite(save_path, blurred_img)

        blur_applied_files.append(f"{sub_dir}/{img_name}")

with open(blur_applied_list_file, "w") as f:
    for file_name in blur_applied_files:
        f.write(file_name + "\n")

print(f"✅ Gaussian Blur")
print(f"📄 블러가 적용된 이미지 목록 저장: {blur_applied_list_file}")
