import time
import cv2
from ultralytics import YOLO
from collections import deque, Counter

def draw_status_bar(img, text, status="info"):
    # status: "disease", "healthy", "none"
    if status == "disease":
        color = (0, 0, 255)      # RED (BGR)
    elif status == "healthy":
        color = (0, 200, 0)      # GREEN
    else:
        color = (0, 255, 255)    # YELLOW

    h, w = img.shape[:2]
    bar_h = 45

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), color, -1)
    alpha = 0.35
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    cv2.putText(img, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# ---------------- Disease Keywords ---------------- #
DISEASE_KEYWORDS = [
    "rust", "blight", "spot", "virus",
    "mold", "scab", "mites", "mildew", "rot"
]

# ---------------- Disease Advice (DISEASE ONLY) ---------------- #
DISEASE_ADVICE = {
    "Apple Scab Leaf disease": "Prune infected leaves, apply fungicide, improve air circulation.",
    "Apple rust leaf disease": "Remove nearby juniper hosts, use sulfur or copper fungicide.",

    "Bell_pepper leaf spot disease": "Use disease-free seeds, apply copper fungicide.",

    "Corn Gray leaf spot disease": "Rotate crops, use resistant varieties, apply fungicide if severe.",
    "Corn leaf blight disease": "Remove crop residue, ensure balanced fertilization.",
    "Corn rust leaf disease": "Apply fungicide early, plant resistant hybrids.",

    "Potato leaf early blight disease": "Use certified seeds, rotate crops, apply fungicide.",
    "Potato leaf late blight disease": "Destroy infected plants, apply systemic fungicide immediately.",

    "Squash Powdery mildew leaf disease": "Apply sulfur fungicide, avoid humid conditions.",

    "Tomato Early blight leaf disease": "Mulch soil, rotate crops, apply fungicide.",
    "Tomato Septoria leaf spot disease": "Remove infected leaves, avoid wet foliage.",
    "Tomato leaf bacterial spot disease": "Use copper sprays, avoid overhead irrigation.",
    "Tomato leaf late blight disease": "Remove plant immediately, apply fungicide.",
    "Tomato leaf mosaic virus disease": "Remove infected plants, disinfect tools.",
    "Tomato leaf yellow virus disease": "Control whiteflies, remove infected plants.",
    "Tomato mold leaf disease": "Improve ventilation, reduce humidity.",
    "Tomato two spotted spider mites leaf disease": "Apply miticide, increase humidity.",

    "grape leaf black rot disease": "Remove infected fruit, apply fungicide early."
}

# ---------------- Runtime Config ---------------- #
CAM_INDEX = 2
CONF_THRES = 0.40
IOU_THRES = 0.50
SMOOTH_N = 7

MODEL_PATH = r"runs\detect\runs\plantdoc_FINAL\weights\best.pt"

# ---------------- Init ---------------- #
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

fps_times = deque(maxlen=30)
label_hist = deque(maxlen=SMOOTH_N)

# ---------------- Main Loop ---------------- #
while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.time()
    results = model.predict(frame, conf=CONF_THRES, iou=IOU_THRES, verbose=False)
    annotated = results[0].plot()

    names = results[0].names
    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:
        cls_ids = boxes.cls.int().tolist()
        cls_names = [names[i] for i in cls_ids]
        raw_label = Counter(cls_names).most_common(1)[0][0]
        label_lower = raw_label.lower()

        if any(k in label_lower for k in DISEASE_KEYWORDS):
            display_label = raw_label + " disease"
        else:
            display_label = raw_label  # healthy leaf

        label_hist.append(display_label)
    else:
        label_hist.append("No detection")



    stable = Counter(label_hist).most_common(1)[0][0]

    #1) Decide status first
    if stable == "No detection":
        status = "none"
        status_text = "NO DETECTION"
    elif stable.endswith("disease"):
        status = "disease"
        status_text = "DISEASE DETECTED"
    else:
        status = "healthy"
        status_text = "HEALTHY LEAF"

    # Advice logic
    if stable == "No detection":
        advice = "Point the camera at a leaf (good light, close distance)."
    elif stable.endswith("disease"):
        advice = DISEASE_ADVICE.get(
            stable,
            "Disease detected. Consult agricultural expert."
        )
    else:
        advice = "Leaf appears healthy. Continue regular monitoring."

    # 3) Advice color based on status
    if status == "disease":
        advice_color = (0, 0, 255)      # red
    elif status == "healthy":
        advice_color = (0, 200, 0)      # green
    else:
        advice_color = (0, 255, 255)    # yellow




    # Draw advice
    y0 = 100
    for i, line in enumerate(advice.split(", ")):
        cv2.putText(annotated, f"Advice: {line}", (10, y0 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(annotated, f"Advice: {line}", (10, y0 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, advice_color, 1)

   
    #5) Draw status bar (top)
    draw_status_bar(annotated, f"{status_text} | {stable}", status=status)
    
        

    
    # FPS
    t1 = time.time()
    fps_times.append(1.0 / max(1e-6, (t1 - t0)))
    fps = sum(fps_times) / len(fps_times)

    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Plant Disease Detection (YOLOv8) - Press Q", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
