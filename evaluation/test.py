import os
import cv2
from ultralytics import YOLO

model_name = 'train10n_50_50_5888_600_br_s'
model_path = f'D:/yolo/runs/detect/{model_name}/weights/best.pt'
model = YOLO(model_path)

video_dir = r'E:\WVD\GT'
log_dir = os.path.join(video_dir, 'log', model_name)
output_dir = os.path.join(video_dir, 'output', model_name)

os.makedirs(log_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

video_files = [f for f in os.listdir(video_dir) if f.endswith('.avi')]

for video_file in video_files:
    video_path = os.path.join(video_dir, video_file)
    log_path = os.path.join(log_dir, os.path.splitext(video_file)[0] + '.txt')
    output_path = os.path.join(output_dir, video_file)

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_id = 0
    with open(log_path, 'w', encoding='utf-8') as log_file:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=0.25, verbose=False)

            frame_name = f'frame_{frame_id:06d}'
            log_file.write(f'frame: {frame_name}\n')

            boxes = results[0].boxes
            if boxes is not None and boxes.xyxy is not None:
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    log_file.write(f'{cls} {conf:.4f} {x1} {y1} {x2} {y2}\n')
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, f'{cls}:{conf:.2f}', (x1, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            else:
                log_file.write('(no detection)\n')

            out.write(frame)
            frame_id += 1

    cap.release()
    out.release()

print("✅ 모든 영상 처리 및 저장 완료")
