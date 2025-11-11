from ultralytics import YOLO
import albumentations as A

DATA_YAML = "config/dataset/VisDrone.yaml"  # paths/classes per your VisDrone setup

# UAV artefacts: motion blur, JPEG compression, gamma darkening, light noise
data_aug = [
    A.MotionBlur(blur_limit=(7, 21), p=0.2),
    A.ImageCompression(quality_range=(70, 100), compression_type="jpeg", p=0.4),
    A.RandomGamma(gamma_limit=(60, 120), p=0.6),
    A.GaussNoise(std_range=(0.02, 0.08), p=0.2),  # ~5–20/255
]

model = YOLO("yolo11n.pt")  # or yolov8n.pt, etc.

results = model.train(
    data=DATA_YAML,
    imgsz=640,
    epochs=200,
    batch=-1,
    cos_lr = True,
    lr0 = 0.001,
    lrf = 0.01,
    weight_decay = 1e-3,
    warmup_epochs = 3.0,
    fraction=1,
    optimizer='AdamW',
    mixup=0.0,      # keep boxes stable; optional
    # hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,  # we handle luminance via gamma here
    augmentations=data_aug,
    plots=True
)
