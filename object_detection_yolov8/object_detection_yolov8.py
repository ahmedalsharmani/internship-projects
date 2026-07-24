"""
Real-Time Object Detection using YOLOv8
Project: AI Lab Engine
Intern: Ahmed Alsharmani | PRN: 22070126137
Organization: AIR GURUJI INTERNATIONAL

Install: pip install ultralytics
Run:     python object_detection_yolov8.py
"""

import cv2
import time
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_NAME       = "yolov8n.pt"   # nano = fastest, auto-downloads on first run
CONFIDENCE       = 0.45           # minimum confidence threshold
WEBCAM_INDEX     = 0
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480

# 80 COCO class colors (cycling palette)
COLORS = [
    (255,  56,  56), (255, 157,  151), (255, 112,  31), (255, 178,  29),
    (207, 210,  49), (72,  249,  10), (146, 204,  23), ( 61, 219, 134),
    ( 26, 147,  52), (  0, 212, 187), ( 44, 153, 168), (  0, 194, 255),
    ( 52,  69, 147), (100,  45, 255), (142,  46, 204), (204,  37, 117),
]

def get_color(class_id):
    return COLORS[class_id % len(COLORS)]


def draw_box(frame, box, label, conf, class_id):
    """Draw bounding box with label on frame."""
    x1, y1, x2, y2 = map(int, box)
    color = get_color(class_id)

    # Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    text    = f"{label} {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)

    # Label text
    cv2.putText(frame, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def draw_ui(frame, fps, obj_count, conf_thresh):
    h, w = frame.shape[:2]

    # Top banner
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.putText(frame, "YOLOv8 Object Detection - AI Lab Engine",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

    # Bottom bar
    cv2.rectangle(frame, (0, h - 38), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, f"FPS: {fps}",
                (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 255), 2)
    cv2.putText(frame, f"Objects: {obj_count}",
                (120, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 100), 2)
    cv2.putText(frame, f"Conf: {conf_thresh:.0%}  |  Q: quit  +/-: confidence",
                (250, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  YOLOv8 Real-Time Object Detection")
    print("  AI Lab Engine | Ahmed Alsharmani")
    print("=" * 55)
    print(f"  Loading model: {MODEL_NAME} ...")

    model = YOLO(MODEL_NAME)
    names = model.names
    print(f"  Model loaded! Classes: {len(names)}")
    print("  Controls: Q=quit | +=increase confidence | -=decrease")
    print("=" * 55)

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    conf_thresh = CONFIDENCE
    prev_time   = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera error.")
            break

        # ── Run YOLO inference ─────────────────────────────
        results    = model(frame, conf=conf_thresh, verbose=False)[0]
        obj_count  = len(results.boxes)

        # ── Draw detections ────────────────────────────────
        for box in results.boxes:
            xyxy     = box.xyxy[0].tolist()
            conf     = float(box.conf[0])
            class_id = int(box.cls[0])
            label    = names[class_id]
            draw_box(frame, xyxy, label, conf, class_id)

        # ── FPS ────────────────────────────────────────────
        curr_time = time.time()
        fps       = int(1 / (curr_time - prev_time + 1e-9))
        prev_time = curr_time
        
        draw_ui(frame, fps, obj_count, conf_thresh)
        cv2.imshow("YOLOv8 Object Detection - AI Lab Engine", frame)

        # ── Key controls ───────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+') or key == ord('='):
            conf_thresh = min(0.95, conf_thresh + 0.05)
            print(f"Confidence: {conf_thresh:.0%}")
        elif key == ord('-'):
            conf_thresh = max(0.10, conf_thresh - 0.05)
            print(f"Confidence: {conf_thresh:.0%}")

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    main()
