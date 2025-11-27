import sys
sys.path.insert(0, '/home/austin/ultralytics')

from ultralytics import YOLO
import os
import csv
import argparse

# Parse arguments
parser = argparse.ArgumentParser(description='Validate YOLO model(s) on VisDrone dataset.')
parser.add_argument('--model', help='Specific model .pt file to validate (e.g., C3Ghost.pt). If omitted, validates all .pt files in results/weights.')
args = parser.parse_args()

# Determine which models to validate
if args.model:
    model_names = [args.model]
else:
    weights_dir = 'results/weights'
    if os.path.exists(weights_dir):
        model_names = [f for f in os.listdir(weights_dir) if f.endswith('.pt')]
    else:
        print(f"Weights directory {weights_dir} not found.")
        model_names = []

if not model_names:
    print("No models to validate.")
    sys.exit(1)

# VisDrone class names
class_names = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

DATA_YAML = "config/dataset/VisDrone.yaml"

# Validate each model
for model_name in model_names:
    model_path = os.path.join("results/weights", model_name)
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found, skipping.")
        continue

    print(f"Validating {model_name}...")

    model = YOLO(model_path, task='detect')

    # Validate the model
    metrics = model.val(
        data=DATA_YAML,
        imgsz=640, 
        split='val',
        name="val_" + os.path.splitext(model_name)[0],
        exist_ok=True
        ) # no arguments needed, dataset and settings remembered

    results_dir = os.path.join("runs", "detect", "val_" + os.path.splitext(model_name)[0])

    # Ensure directory exists
    os.makedirs(results_dir, exist_ok=True)

    # Save metrics to CSV
    csv_path = os.path.join(results_dir, f"mAPs_{os.path.splitext(model_name)[0]}.csv")
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # write both mAP50 (per-class if available) and mAP50-95
        writer.writerow(['Class', 'mAP50', 'mAP50-95'])

        # try to locate per-class mAP50-like attributes on metrics.box
        per_class_map50 = None
        candidates = ('ap50', 'ap', 'ap50s', 'maps50', 'map50s', 'maps_50')
        for attr in candidates:
            val = getattr(metrics.box, attr, None)
            if val is None:
                continue
            try:
                lst = list(val)
            except Exception:
                # not iterable
                continue
            if len(lst) == len(class_names):
                per_class_map50 = lst
                break

        # overall values
        overall_map50_95 = getattr(metrics.box, 'map', None) or getattr(metrics.box, 'map50_95', None) or getattr(metrics.box, 'map50_95', None)
        overall_map50 = getattr(metrics.box, 'map50', None) or getattr(metrics.box, 'ap50', None)
        # write overall row
        writer.writerow(['all', overall_map50, overall_map50_95])

        # write per-class rows
        for i, cls_name in enumerate(class_names):
            map95 = metrics.box.maps[i] if i < len(metrics.box.maps) else ''
            map50 = ''
            if per_class_map50 is not None and i < len(per_class_map50):
                map50 = per_class_map50[i]
            writer.writerow([cls_name, map50, map95])

    print(f"Results saved to {csv_path}")