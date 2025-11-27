import cv2

def plot_gt_and_pred(img_path, model, gt_label_path, output_path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    # Draw ground truth boxes (green)
    if gt_label_path.exists():
        with open(gt_label_path) as f:
            for line in f:
                parts = line.strip().split()
                cls, x, y, bw, bh = map(float, parts)
                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)  # green

    # Draw predicted boxes (red)
    results = model(img_path)
    for box in results[0].boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,255), 2)  # red

    cv2.imwrite(str(output_path), img)