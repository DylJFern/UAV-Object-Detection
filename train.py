import sys
sys.path.insert(0, '/home/austin/ultralytics')

from ultralytics import YOLO
import albumentations as A
import os
from argparse import ArgumentParser

parser = ArgumentParser(prog="training_scheduler")
parser.add_argument('--model-name', '-mn', type=str, required=True, help='model config path')

args = parser.parse_args()

DATA_YAML = "config/dataset/VisDrone.yaml"  # paths/classes per your VisDrone setup

# UAV artefacts: motion blur, JPEG compression, gamma darkening, light noise
# data_aug = [
#     A.MotionBlur(blur_limit=(7, 21), p=0.2),
#     A.ImageCompression(quality_range=(70, 90), compression_type="jpeg", p=0.4),
#     A.RandomGamma(gamma_limit=(60, 120), p=0.6),
#     A.GaussNoise(std_range=(0.02, 0.08), p=0.2),  # ~5–20/255
# ]

MODEL_YAML = args.model_name

model = YOLO(os.path.join("config/model", MODEL_YAML)).load("yolo11n.pt")

results = model.train(
    data=DATA_YAML,
    imgsz=640,
    epochs=200,
    batch=8,
    cos_lr = True,
    lr0 = 0.001,
    lrf = 0.01,
    weight_decay = 1e-3,
    warmup_epochs = 2.0,
    fraction=1,
    optimizer='AdamW',
    mixup=0.0,
    plots=True,
    name="train_" + os.path.splitext(MODEL_YAML)[0],
    exist_ok=True
)

