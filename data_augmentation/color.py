import os
import cv2
import numpy as np
from tqdm import tqdm


source_base_dir = r"D:\data_50_50_5888_split"
target_base_dir = r"D:\data_50_50_5888_hsv\images"

sub_dirs = ["train/noise", "val/noise"]

def change_hsv(image, hue_shift=15, sat_shift=40, val_shift=25):
    """
    - hue_shift: (0~179)
    - sat_shift: (0~255)
    - val_shift: (0~255)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    h = (h + hue_shift) % 180  # 색조
    s = np.clip(s + sat_shift, 0, 255)  # 채도
    v = np.clip(v + val_shift, 0, 255)  # 밝기

    hsv_transformed = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv_transformed, cv2.COLOR_HSV2BGR)  

for sub_dir in sub_dirs:
    source_dir = os.path.join(source_base_dir, sub_dir)
    target_dir = os.path.join(target_base_dir, sub_dir)

    os.makedirs(target_dir, exist_ok=True)

    image_files = [f for f in os.listdir(source_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    print(f"📌 Processing {sub_dir}: {len(image_files)} images found.")

    for image_file in tqdm(image_files, desc=f"Processing {sub_dir}"):
        source_image_path = os.path.join(source_dir, image_file)
        target_image_path = os.path.join(target_dir, image_file)

        try:
            image = cv2.imread(source_image_path)
            if image is None:
                raise ValueError("이미지를 읽을 수 없습니다.")

            hsv_image = change_hsv(image, hue_shift=15, sat_shift=40, val_shift=25)

            cv2.imwrite(target_image_path, hsv_image)

        except Exception as e:
            print(f"⚠️ 문제 발생: {image_file} - {str(e)} (이미지를 건너뜀)")

print("✅ HSV 색상 변환 완료.")
