from ultralytics import YOLO

# Load a model
model = YOLO("results/yolov11n_baseline/weights/best.pt")  # load a custom model

# Validate the model
metrics = model.predict(
    source="/media/austin/Local Disk/dataset/images/test/0000120_05373_d_0000103.jpg",
    batch=1,
    imgsz=640,
    save=True,
    show_labels=False,
    show_boxes=True)  # no arguments needed, dataset and settings remembered
