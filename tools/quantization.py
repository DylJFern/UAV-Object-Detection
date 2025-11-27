from ultralytics import YOLO

# Load a pretrained YOLO11 model
model = YOLO("results/yolov11n_baseline/weights/best.pt")
DATA_YAML = "config/dataset/VisDrone.yaml" 

# Export the model to TensorRT engine with half-precision enabled
# The 'half=True' argument ensures weights are converted to FP16
model.export(format="engine", 
             data=DATA_YAML,
             int8=True)
