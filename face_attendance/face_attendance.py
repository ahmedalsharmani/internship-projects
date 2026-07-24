"""
Face Recognition Attendance System (Real-Time)
Project: AI Lab Engine
Intern: Ahmed Alsharmani | PRN: 22070126137
Organization: AIR GURUJI INTERNATIONAL

Uses: OpenCV + cvzone (no dlib, no face_recognition needed)
Run in (gesture) environment: python face_attendance.py

HOW TO USE:
  1. Run the script
  2. Press 'r' to register your face (enter your name when prompted)
  3. Press 's' to start recognition mode
  4. Attendance is saved to attendance.csv
"""

import cv2
import numpy as np
import csv
import os
import time
import pickle
from datetime import datetime
from cvzone.FaceDetectionModule import FaceDetector

# ── Config ─────────────────────────────────────────────────────────────────────
ENCODINGS_FILE  = "face_data.pkl"
ATTENDANCE_FILE = "attendance.csv"
PHOTOS_DIR      = "registered_faces"   # folder where face photos are saved
FRAME_WIDTH     = 640
FRAME_HEIGHT    = 480

# ── Attendance CSV ─────────────────────────────────────────────────────────────
def init_csv():
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["Name", "Date", "Time", "Status"])

def mark_attendance(name, marked_today):
    if name in marked_today:
        return marked_today
    now = datetime.now()
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow([name, now.strftime("%Y-%m-%d"),
                                 now.strftime("%H:%M:%S"), "Present"])
    marked_today.add(name)
    print(f"  ✓ Attendance marked: {name} at {now.strftime('%H:%M:%S')}")
    return marked_today

# ── Face data: save/load ───────────────────────────────────────────────────────
def load_faces():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {}   # {name: [hist1, hist2, ...]}

def save_faces(faces):
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(faces, f)

# ── Face "encoding" using histogram ───────────────────────────────────────────
def encode_face(face_img):
    """Create a color histogram as a simple face signature."""
    resized = cv2.resize(face_img, (64, 64))
    hist = []
    for ch in range(3):
        h = cv2.calcHist([resized], [ch], None, [32], [0, 256])
        hist.extend(h.flatten())
    return np.array(hist, dtype=np.float32)

def compare_faces(known_faces, test_enc, threshold=0.75):
    """Compare test encoding to known faces using histogram correlation."""
    best_name  = "Unknown"
    best_score = -1

    for name, encodings in known_faces.items():
        for enc in encodings:
            score = cv2.compareHist(enc, test_enc, cv2.HISTCMP_CORREL)
            if score > best_score:
                best_score = score
                best_name  = name if score > threshold else "Unknown"

    return best_name, best_score

# ── Draw UI ────────────────────────────────────────────────────────────────────
def draw_ui(frame, mode, fps, marked_today, total_known, msg=""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.putText(frame, "Face Attendance System - AI Lab Engine",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)

    cv2.rectangle(frame, (0, h - 55), (w, h), (20, 20, 20), -1)
    mode_color = (0, 255, 100) if mode == "RECOGNIZE" else (0, 200, 255)
    cv2.putText(frame, f"Mode: {mode}", (12, h - 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
    cv2.putText(frame, f"FPS: {fps} | Faces: {total_known} | Marked: {len(marked_today)}",
                (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, "R=Register  S=Recognize  Q=Quit",
                (w - 280, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    if msg:
        cv2.putText(frame, msg, (12, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    # Attendance list
    for i, name in enumerate(sorted(marked_today)):
        cv2.putText(frame, f"✓ {name}", (12, 90 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 1)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Face Recognition Attendance System")
    print("  AI Lab Engine | Ahmed Alsharmani")
    print("=" * 55)
    print("  R = Register your face")
    print("  S = Start recognition")
    print("  Q = Quit")
    print("=" * 55)

    init_csv()
    known_faces  = load_faces()
    marked_today = set()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    detector  = FaceDetector(minDetectionCon=0.75)
    prev_time = time.time()
    mode      = "REGISTER" if not known_faces else "RECOGNIZE"
    msg       = ""
    msg_timer = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time + 1e-9))
        prev_time = curr_time

        # Detect faces
        frame, bboxs = detector.findFaces(frame, draw=False)

        for bbox in bboxs:
            x, y, w, h = bbox["bbox"]
            score = bbox["score"][0]

            # Draw box
            color = (0, 255, 0) if mode == "RECOGNIZE" else (0, 200, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Extract face ROI
            pad = 10
            y1 = max(0, y - pad); y2 = min(frame.shape[0], y + h + pad)
            x1 = max(0, x - pad); x2 = min(frame.shape[1], x + w + pad)
            face_roi = frame[y1:y2, x1:x2]

            if face_roi.size == 0:
                continue

            if mode == "RECOGNIZE" and known_faces:
                enc  = encode_face(face_roi)
                name, score_val = compare_faces(known_faces, enc)
                conf = f"{score_val:.2f}"

                label_color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y + h), (x + w, y + h + 30), label_color, -1)
                cv2.putText(frame, f"{name} ({conf})", (x + 4, y + h + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if name != "Unknown":
                    marked_today = mark_attendance(name, marked_today)

        # Message timer
        if msg and time.time() - msg_timer > 3:
            msg = ""

        draw_ui(frame, mode, fps, marked_today, len(known_faces), msg)
        cv2.imshow("Face Attendance - AI Lab Engine", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('s'):
            mode = "RECOGNIZE"
            msg  = "Recognition mode ON"
            msg_timer = time.time()
            print("Switched to RECOGNITION mode")

        elif key == ord('r'):
            # Register: capture current face
            mode = "REGISTER"
            cv2.imshow("Face Attendance - AI Lab Engine", frame)
            cv2.waitKey(500)

            # Ask for name in terminal
            name = input("Enter name to register: ").strip().title()
            if not name:
                continue

            # Capture 10 samples
            print(f"  Capturing face samples for '{name}'... look at camera")
            samples = []
            for i in range(10):
                ret2, f2 = cap.read()
                if not ret2:
                    continue
                f2 = cv2.flip(f2, 1)
                f2, bx = detector.findFaces(f2, draw=False)
                if bx:
                    bdata = bx[0]["bbox"]
                    xf, yf, wf, hf = bdata
                    roi = f2[max(0,yf-10):yf+hf+10, max(0,xf-10):xf+wf+10]
                    if roi.size > 0:
                        samples.append(encode_face(roi))
                time.sleep(0.1)

            if samples:
                if name not in known_faces:
                    known_faces[name] = []
                known_faces[name].extend(samples)
                save_faces(known_faces)

                # ── Save a visible photo ───────────────────
                os.makedirs(PHOTOS_DIR, exist_ok=True)
                ret3, f3 = cap.read()
                if ret3:
                    f3 = cv2.flip(f3, 1)
                    f3, bx3 = detector.findFaces(f3, draw=False)
                    if bx3:
                        xp, yp, wp, hp = bx3[0]["bbox"]
                        pad = 20
                        face_photo = f3[max(0,yp-pad):yp+hp+pad,
                                        max(0,xp-pad):xp+wp+pad]
                        if face_photo.size > 0:
                            photo_path = os.path.join(PHOTOS_DIR, f"{name}.jpg")
                            cv2.imwrite(photo_path, face_photo)
                            print(f"  📷 Photo saved: {photo_path}")

                msg = f"Registered: {name} ({len(samples)} samples)"
                msg_timer = time.time()
                print(f"  ✓ {msg}")
            else:
                msg = "No face detected! Try again."
                msg_timer = time.time()
                print("  ✗ No face detected during registration")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nAttendance saved to: {ATTENDANCE_FILE}")
    print(f"Total marked: {len(marked_today)}")
    print("Session ended.")

if __name__ == "__main__":
    main()
