import os
import cv2
import numpy as np
from tqdm import tqdm

source_base_dir = r"D:\data_5_5_5888_split"
target_base_dir = r"D:\data_5_5_5888_run_sp_0.005\images"

sub_dirs = ["train/noise", "val/noise"]

noise_applied_list_file = os.path.join(target_base_dir, "noise_applied_list.txt")

def add_salt_pepper_noise(image, salt_prob=0.005, pepper_prob=0.005):
    noisy_image = image.copy()
    
    num_salt = int(salt_prob * image.size)  
    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
    noisy_image[coords[0], coords[1], :] = 255  

    num_pepper = int(pepper_prob * image.size)
    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
    noisy_image[coords[0], coords[1], :] = 0  
    
    return noisy_image

noise_applied_files = []

for sub_dir in sub_dirs:
    source_path = os.path.join(source_base_dir, sub_dir)
    target_path = os.path.join(target_base_dir, sub_dir)

    os.makedirs(target_path, exist_ok=True)

    image_files = [f for f in os.listdir(source_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"Processing {sub_dir}: {len(image_files)} images will have noise.")

    for img_name in tqdm(image_files, desc=f"Processing {sub_dir}"):
        img_path = os.path.join(source_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Warning: {img_path} is not a valid image.")
            continue

        noisy_img = add_salt_pepper_noise(img, salt_prob=0.005, pepper_prob=0.005)
        save_path = os.path.join(target_path, img_name)  
        cv2.imwrite(save_path, noisy_img)

        noise_applied_files.append(f"{sub_dir}/{img_name}")

with open(noise_applied_list_file, "w") as f:
    for file_name in noise_applied_files:
        f.write(file_name + "\n")

print(f"✅ 모든 노이즈 추가 완료!")
print(f"📄 노이즈가 적용된 이미지 목록 저장: {noise_applied_list_file}")