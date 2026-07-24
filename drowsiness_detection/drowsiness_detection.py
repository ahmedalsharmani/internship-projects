"""
Driver Drowsiness Detection (Real-Time) - Professional EAR Method
Project: AI Lab Engine
Intern: Ahmed Alsharmani | PRN: 22070126137
Organization: AIR GURUJI INTERNATIONAL

Uses: MediaPipe Face Mesh + OpenCV
Run:  conda activate gesture
      python drowsiness_detection.py

METHOD: Eye Aspect Ratio (EAR)
  EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
  Eyes OPEN  → EAR high (~0.3)
  Eyes CLOSED → EAR low  (~0.15)
"""

import cv2
import time
import numpy as np
import mediapipe as mp

# ── MediaPipe Setup ────────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_draw      = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# MediaPipe Face Mesh eye landmark indices
# Left eye
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
# Right eye
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ── Configuration ──────────────────────────────────────────────────────────────
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
EAR_THRESHOLD       = 0.22   # below this = eyes closed
CLOSED_FRAMES_LIMIT = 20     # frames before alert triggers

# ── EAR Calculation ────────────────────────────────────────────────────────────
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def calculate_ear(landmarks, eye_indices, w, h):
    """
    Calculate Eye Aspect Ratio from 6 landmark points.
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * w, lm.y * h))

    # Vertical distances
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    # Horizontal distance
    h1 = euclidean(pts[0], pts[3])

    ear = (v1 + v2) / (2.0 * h1) if h1 > 0 else 0
    return ear
   
def draw_eye_contour(frame, landmarks, eye_indices, w, h, color):
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        x  = int(lm.x * w)
        y  = int(lm.y * h)
        pts.append((x, y))
        cv2.circle(frame, (x, y), 2, color, -1)
    # Draw contour
    for i in range(len(pts)):
        cv2.line(frame, pts[i], pts[(i+1) % len(pts)], color, 1)

# ── Alert Overlay ──────────────────────────────────────────────────────────────
def trigger_alert(frame, level):
    h, w = frame.shape[:2]
    if level == 1:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 165, 255), 8)
        cv2.putText(frame, "WARNING: EYES CLOSING",
                    (w//2 - 210, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
    elif level == 2:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 12)
        cv2.putText(frame, "DROWSY! WAKE UP!",
                    (w//2 - 190, h//2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(frame, "PLEASE STOP THE VEHICLE",
                    (w//2 - 210, h//2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

# ── Draw UI ────────────────────────────────────────────────────────────────────
def draw_ui(frame, fps, ear, closed_count, status, status_color):
    h, w = frame.shape[:2]

    # Top banner
    cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.putText(frame, "Driver Drowsiness Detection - AI Lab Engine",
                (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
    cv2.putText(frame, f"FPS: {fps}", (w - 110, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 255), 2)

    # Bottom bar
    cv2.rectangle(frame, (0, h - 60), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, f"Status: {status}", (12, h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)

    # EAR bar
    bx, by, bw2, bh2 = 12, h - 20, 180, 12
    cv2.rectangle(frame, (bx, by), (bx + bw2, by + bh2), (60, 60, 60), -1)
    fill = int(min(ear / 0.4, 1.0) * bw2)
    bar_color = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
    cv2.rectangle(frame, (bx, by), (bx + fill, by + bh2), bar_color, -1)
    cv2.putText(frame, f"EAR: {ear:.3f} (thresh:{EAR_THRESHOLD})",
                (bx + bw2 + 8, by + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

    cv2.putText(frame, f"Closed: {closed_count}/{CLOSED_FRAMES_LIMIT}",
                (w - 220, h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.putText(frame, "Q: quit  |  T: test alert",
                (w - 220, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Driver Drowsiness Detection (EAR Method)")
    print("  AI Lab Engine | Ahmed Alsharmani")
    print("=" * 55)
    print(f"  EAR Threshold : {EAR_THRESHOLD}")
    print(f"  Alert after   : {CLOSED_FRAMES_LIMIT} frames")
    print("  Q = Quit  |  T = Test alert")
    print("=" * 55)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    prev_time    = time.time()
    closed_count = 0
    test_alert   = False
    alert_start  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        h, w      = frame.shape[:2]
        curr_time = time.time()
        fps       = int(1 / (curr_time - prev_time + 1e-9))
        prev_time = curr_time

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        ear          = 0.0
        status       = "No Face Detected"
        status_color = (180, 180, 180)
        alert_level  = 0

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # Calculate EAR for both eyes
            left_ear  = calculate_ear(landmarks, LEFT_EYE,  w, h)
            right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
            ear       = (left_ear + right_ear) / 2.0

            # Draw eye contours
            eye_color = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
            draw_eye_contour(frame, landmarks, LEFT_EYE,  w, h, eye_color)
            draw_eye_contour(frame, landmarks, RIGHT_EYE, w, h, eye_color)

            # Update closed frame count
            if ear < EAR_THRESHOLD:
                closed_count += 1
            else:
                closed_count = max(0, closed_count - 2)

            # Status
            if closed_count == 0:
                status       = "ALERT - Eyes Open"
                status_color = (0, 255, 0)
            elif closed_count < CLOSED_FRAMES_LIMIT // 2:
                status       = "CAUTION - Eyes Closing"
                status_color = (0, 165, 255)
                alert_level  = 1
            else:
                status       = "DROWSY! WAKE UP!"
                status_color = (0, 0, 255)
                alert_level  = 2
                print("\a", end="", flush=True)
        else:
            closed_count = 0

        if test_alert:
            alert_level = 2
            if time.time() - alert_start > 3:
                test_alert = False

        if alert_level > 0:
            trigger_alert(frame, alert_level)

        draw_ui(frame, fps, ear, closed_count, status, status_color)
        cv2.imshow("Driver Drowsiness Detection - AI Lab Engine", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('t'):
            test_alert  = True
            alert_start = time.time()
            print("  Testing alert...")

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")

if __name__ == "__main__":
    main()
