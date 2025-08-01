import cv2
import time
import os
from ultralytics import YOLO

model_name = 'yolov10n.pt'
model_path = f'D:/yolo/{model_name}'
model = YOLO(model_path)

video_dir = r'E:\WVD_SV_CUT'
output_log = r"E:\yolovpp\yolo10n_stream_log.txt"

log_lines = []
total_frames = 0
total_time = 0.0
video_count = 0


for filename in os.listdir(video_dir):
    if not filename.lower().endswith(('.mp4', '.avi', '.mov')):
        continue

    video_path = os.path.join(video_dir, filename)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"⚠️ Cannot open video: {filename}")
        continue

    frame_count = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        model.predict(source=frame, verbose=False, device=0)
        frame_count += 1

    end = time.time()
    cap.release()

    elapsed = end - start
    total_frames += frame_count
    total_time += elapsed
    video_count += 1

    fps = frame_count / elapsed
    latency = (elapsed / frame_count) * 1000
    print(f"🎥 {filename} - {frame_count} frames → {fps:.2f} FPS, {latency:.2f} ms/frame")

avg_fps = total_frames / total_time
avg_latency = (total_time / total_frames) * 1000

log_lines.append("\n📊 Summary")
log_lines.append(f"Total Videos: {video_count}")
log_lines.append(f"Total Frames: {total_frames}")
log_lines.append(f"Total Time: {total_time:.2f} sec")
log_lines.append(f"⚡ Average FPS: {avg_fps:.2f}")
log_lines.append(f"⏱️ Average Latency: {avg_latency:.2f} ms")


with open(output_log, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))