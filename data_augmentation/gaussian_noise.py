import os
import cv2
import numpy as np
from tqdm import tqdm

source_base_dir = r"D:\data_5_5_5888_split"
target_base_dir = r"D:\data_5_5_5888_run_gn_20\images"

sub_dirs = ["train/noise", "val/noise"]

noise_applied_list_file = os.path.join(target_base_dir, "noise_applied_list.txt")

def add_gaussian_noise(image, mean=0, std=20):
    noise = np.random.normal(mean, std, image.shape).astype(np.int16) 
    noisy_image = image.astype(np.int16) + noise  
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)  
    return noisy_image

noise_applied_files = []

for sub_dir in sub_dirs:
    source_path = os.path.join(source_base_dir, sub_dir)
    target_path = os.path.join(target_base_dir, sub_dir)

    os.makedirs(target_path, exist_ok=True)

    image_files = [f for f in os.listdir(source_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"Processing {sub_dir}: {len(image_files)} images will have Gaussian noise.")

    for img_name in tqdm(image_files, desc=f"Processing {sub_dir}"):
        img_path = os.path.join(source_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Warning: {img_path} is not a valid image.")
            continue

        #noisy_img = add_gaussian_noise(img, mean=0, std=10)
        #noisy_img = add_gaussian_noise(img, mean=0, std=5)  
        noisy_img = add_gaussian_noise(img, mean=0, std=20) 

        save_path = os.path.join(target_path, img_name)  
        cv2.imwrite(save_path, noisy_img)

        noise_applied_files.append(f"{sub_dir}/{img_name}")

with open(noise_applied_list_file, "w") as f:
    for file_name in noise_applied_files:
        f.write(file_name + "\n")

print(f"✅ 노이즈 추가 완료!")
print(f"📄 노이즈가 적용된 이미지 목록 저장: {noise_applied_list_file}")
