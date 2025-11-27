from ultralytics import YOLO

# 1. Load your custom ONNX model
# Explicitly set the task (detect, segment, etc.) to avoid the warning
model = YOLO("results/weights/baseline_INT8.engine", task="detect")

# 2. Run validation
# This calculates mAP and measures inference speed on the GPU (device=0)
results = model.val(
    data="config/dataset/VisDrone.yaml",
    imgsz=640,
    device=0,
    int8=True  # Ensures proper handling if supported by the backend
)

# 3. Print speed results
print(results.speed) 
# Output example: {'preprocess': 0.5, 'inference': 8.2, 'postprocess': 0.7}