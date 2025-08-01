import os
import xml.etree.ElementTree as ET
from collections import defaultdict
import pandas as pd

IMG_WIDTH = 800
IMG_HEIGHT = 500
IOU_THRESHOLD = 0.5

def compute_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    box1Area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box2Area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    return interArea / (box1Area + box2Area - interArea + 1e-6)

def load_predictions(pred_log_file):
    pred_dict = defaultdict(list)
    current_frame = ""
    with open(pred_log_file, 'r') as f:
        for line in f:
            if line.startswith("frame:"):
                current_frame = line.strip().split(":")[1].strip()
            else:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                _, conf, xmin, ymin, xmax, ymax = map(float, parts)
                pred_dict[current_frame].append([xmin, ymin, xmax, ymax, conf])
    return pred_dict

def parse_cvat_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    gt_dict = defaultdict(list)

    for track in root.findall('track'):
        for box in track.findall('box'):
            frame = f"frame_{int(box.attrib['frame']):06d}"
            xtl = float(box.attrib['xtl'])
            ytl = float(box.attrib['ytl'])
            xbr = float(box.attrib['xbr'])
            ybr = float(box.attrib['ybr'])
            gt_dict[frame].append([xtl, ytl, xbr, ybr])

    for image in root.findall('image'):
        frame = os.path.splitext(image.attrib['name'])[0]
        for box in image.findall('box'):
            xtl = float(box.attrib['xtl'])
            ytl = float(box.attrib['ytl'])
            xbr = float(box.attrib['xbr'])
            ybr = float(box.attrib['ybr'])
            gt_dict[frame].append([xtl, ytl, xbr, ybr])
    return gt_dict

def average_precision(recalls, precisions):
    recalls = [0.0] + recalls + [1.0]
    precisions = [0.0] + precisions + [0.0]
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    indices = [i for i in range(1, len(recalls)) if recalls[i] != recalls[i - 1]]
    ap = sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in indices)
    return ap

def evaluate(gt_dict, pred_dict):
    tp, fp, fn = 0, 0, 0
    all_ious = []
    conf_and_match = []

    all_frames = set(gt_dict.keys()).union(set(pred_dict.keys()))

    for frame in sorted(all_frames):
        gt_boxes = gt_dict.get(frame, [])
        pred_boxes = sorted(pred_dict.get(frame, []), key=lambda x: -x[4])
        matched = set()

        for p in pred_boxes:
            pred_box = p[:4]
            conf = p[4]
            ious = [compute_iou(pred_box, gt) for gt in gt_boxes]
            if not ious:
                fp += 1
                conf_and_match.append((conf, 0))
                continue
            max_iou = max(ious)
            max_idx = ious.index(max_iou)
            if max_iou >= IOU_THRESHOLD and max_idx not in matched:
                tp += 1
                matched.add(max_idx)
                all_ious.append(max_iou)
                conf_and_match.append((conf, 1))
            else:
                fp += 1
                conf_and_match.append((conf, 0))
        fn += len(gt_boxes) - len(matched)

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0.0

    conf_and_match.sort(reverse=True)
    tps = [m for _, m in conf_and_match]
    fps = [1 - m for _, m in conf_and_match]
    cum_tp = [sum(tps[:i + 1]) for i in range(len(tps))]
    cum_fp = [sum(fps[:i + 1]) for i in range(len(fps))]
    precisions = [cum_tp[i] / (cum_tp[i] + cum_fp[i] + 1e-6) for i in range(len(tps))]
    recalls = [cum_tp[i] / (tp + fn + 1e-6) for i in range(len(tps))]
    ap = average_precision(recalls, precisions)

    return tp, fp, fn, precision, recall, f1, mean_iou, ap

def summarize_by_model(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"❌ 요약 대상 CSV 없음: {input_path}")
        return

    df = pd.read_csv(input_path)

    if "Model" not in df.columns:
        print("❌ Model 열 없음")
        return

    summary = df.groupby("Model").agg({
        "TP": "sum",
        "FP": "sum",
        "FN": "sum",
        "Precision": "mean",
        "Recall": "mean",
        "F1 Score": "mean",
        "mean IoU": "mean",
        "mAP@0.5": "mean"
    }).reset_index()

    summary = summary.round(4)
    summary.to_csv(output_path, index=False)
    print(f"✅ 모델별 평균 요약: {output_path}")
    print(summary)

def main():
    GT_ROOT = "E:/WVD_GT"
    PRED_ROOT = "E:/WVD/GT/log/original"
    OUTPUT_PATH = os.path.join(PRED_ROOT, "detection_evaluation_summary.csv")
    MODELWISE_OUTPUT = os.path.join(PRED_ROOT, "modelwise_summary.csv")

    results = []

    for model_folder in os.listdir(PRED_ROOT):
        model_path = os.path.join(PRED_ROOT, model_folder)
        if not os.path.isdir(model_path):
            continue

        for pred_file in os.listdir(model_path):
            if not pred_file.endswith(".txt"):
                continue

            video_name = os.path.splitext(pred_file)[0]
            pred_log_path = os.path.join(model_path, pred_file)
            
            gt_xml_path = os.path.join(GT_ROOT, video_name, "annotations.xml")

            if not os.path.exists(gt_xml_path):
                print(f"❌ GT XML 없음: {gt_xml_path}")
                continue

            try:
                gt_dict = parse_cvat_xml(gt_xml_path)
                pred_dict = load_predictions(pred_log_path)
                tp, fp, fn, prec, rec, f1, miou, ap = evaluate(gt_dict, pred_dict)

                results.append({
                    "Model": model_folder,
                    "Video": video_name,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1 Score": round(f1, 4),
                    "mean IoU": round(miou, 4),
                    "mAP@0.5": round(ap, 4)
                })
            except Exception as e:
                results.append({
                    "Model": model_folder,
                    "Video": video_name,
                    "Error": str(e)
                })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n📊 결과 저장 완료: {OUTPUT_PATH}")
    summarize_by_model(OUTPUT_PATH, MODELWISE_OUTPUT)

if __name__ == "__main__":
    main()
