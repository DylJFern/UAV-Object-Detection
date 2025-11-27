import subprocess
import time

# List of configurations you want to run
configs = [
    "yolo11n_CoordAtt.yaml"
    ]

for config in configs:
    print(f"--- Starting training for {config} ---")
    
    # This runs the command and waits for it to finish
    try:
        subprocess.run(["python", "train.py", "--model-name", config], check=True)
        print(f"--- Finished {config} successfully ---")
    except subprocess.CalledProcessError:
        print(f"!!! Error occurred in {config}. Moving to next job. !!!")
    
    # Optional: Cooldown for GPU/CPU (e.g., 10 seconds)
    time.sleep(10)