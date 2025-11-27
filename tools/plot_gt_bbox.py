import argparse
import cv2
import os
from typing import List, Tuple

def read_labels(label_path: str) -> List[Tuple[int, float, float, float, float]]:
    labels = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            x_c, y_c, w, h = map(float, parts[1:5])
            labels.append((cls, x_c, y_c, w, h))
    return labels

def load_class_names(classes_path: str):
    if classes_path and os.path.isfile(classes_path):
        with open(classes_path, "r") as f:
            return [l.strip() for l in f.readlines()]
    return None

def color_for_cls(cls: int):
    # force all boxes/text backgrounds to red (BGR)
    return (0, 0, 255)

def draw_boxes(img, labels, class_names=None, thickness=2):
    h, w = img.shape[:2]
    for cls, x_c, y_c, bw, bh in labels:
        cx = x_c * w
        cy = y_c * h
        bw_px = bw * w
        bh_px = bh * h
        x1 = int(round(cx - bw_px / 2))
        y1 = int(round(cy - bh_px / 2))
        x2 = int(round(cx + bw_px / 2))
        y2 = int(round(cy + bh_px / 2))
        # clip
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        color = color_for_cls(cls)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=thickness)

        label = str(cls) if class_names is None else (class_names[cls] if cls < len(class_names) else str(cls))
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # filled background for text
        # cv2.rectangle(img, (x1, y1 - text_h - 6), (x1 + text_w + 6, y1), color, -1)
        # cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    return img

def infer_label_path(image_path: str) -> str:
    base, _ = os.path.splitext(image_path)
    return base + ".txt"

def main():
    parser = argparse.ArgumentParser(description="Draw VisDrone YOLO-format ground truth boxes on an image.")
    parser.add_argument("image", help="Path to the image file (jpg/png).")
    parser.add_argument("--labels", "-l", help="Path to label txt file. If omitted will use same basename as image with .txt.")
    parser.add_argument("--classes", "-c", help="Optional classes file (one name per line).")
    parser.add_argument("--out", "-o", help="Output image path. Defaults to <image>_gt.jpg")
    parser.add_argument("--show", action="store_true", help="Show image with cv2.imshow (requires display).")
    args = parser.parse_args()

    img_path = args.image
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    label_path = args.labels if args.labels else infer_label_path(img_path)
    if not os.path.isfile(label_path):
        raise FileNotFoundError(f"Label file not found: {label_path}")

    img = cv2.imread(img_path)
    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")

    labels = read_labels(label_path)
    class_names = load_class_names(args.classes) if args.classes else None

    out_img = draw_boxes(img.copy(), labels, class_names=class_names)

    out_path = args.out if args.out else os.path.splitext(img_path)[0] + "_gt.jpg"
    # If user passed a directory (or a path without extension), write image inside it.
    if os.path.isdir(out_path) or out_path.endswith(os.path.sep):
        os.makedirs(out_path, exist_ok=True)
        fname = os.path.basename(os.path.splitext(img_path)[0]) + "_gt.jpg"
        out_path = os.path.join(out_path, fname)
    else:
        root, ext = os.path.splitext(out_path)
        if ext == "":
            # treat extensionless path as directory
            os.makedirs(out_path, exist_ok=True)
            fname = os.path.basename(os.path.splitext(img_path)[0]) + "_gt.jpg"
            out_path = os.path.join(out_path, fname)
        else:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    if not cv2.imwrite(out_path, out_img):
        raise RuntimeError(f"cv2.imwrite failed for {out_path}")
    print(f"Saved: {out_path}")

    if args.show:
        cv2.imshow("GT bboxes", out_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()