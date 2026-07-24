"""
Hand Gesture Recognition (Real-Time)
Project: AI Lab Engine
Intern: Ahmed Alsharmani | PRN: 22070126137
Organization: AIR GURUJI INTERNATIONAL
Run in: (gesture) conda environment
"""

import cv2
import time
from cvzone.HandTrackingModule import HandDetector

# ── Setup ──────────────────────────────────────────────────────────────────────
cap      = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

detector  = HandDetector(detectionCon=0.75, maxHands=2)
prev_time = 0

# ── Gesture map ────────────────────────────────────────────────────────────────
def classify(fingers):
    f = fingers
    if   f == [0,0,0,0,0]: return "Fist",          (0,   0,   255)
    elif f == [1,1,1,1,1]: return "Open Hand",      (0,   255, 0  )
    elif f == [0,1,0,0,0]: return "Pointing",       (0,   200, 255)
    elif f == [0,1,1,0,0]: return "Peace Sign",     (255, 255, 0  )
    elif f == [1,0,0,0,0]: return "Thumbs Up",      (0,   165, 255)
    elif f == [0,0,0,0,1]: return "Pinky Up",       (255, 0,   255)
    elif f == [1,0,0,0,1]: return "Rock Sign",      (128, 0,   255)
    elif f == [1,1,0,0,0]: return "Gun Gesture",    (255, 128, 0  )
    elif f == [0,1,1,1,1]: return "Four Fingers",   (0,   255, 128)
    elif f == [1,1,1,0,0]: return "Three Fingers",  (128, 255, 0  )
    else:                  return "Unknown",        (200, 200, 200)

print("Hand Gesture Recognition started. Press 'q' to quit.")

# ── Main loop ──────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame     = cv2.flip(frame, 1)
    curr_time = time.time()
    fps       = int(1 / (curr_time - prev_time + 1e-9))
    prev_time = curr_time

    # Detect hands
    hands, frame = detector.findHands(frame, draw=True)

    gesture   = "No Hand Detected"
    color     = (180, 180, 180)
    hand_info = "-"

    if hands:
        hand      = hands[0]
        fingers   = detector.fingersUp(hand)
        gesture, color = classify(fingers)
        hand_info = hand["type"]  # Left / Right

        # Show finger count
        total = fingers.count(1)
        cv2.putText(frame, f"Fingers: {total}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # If two hands detected
        if len(hands) > 1:
            hand2     = hands[1]
            fingers2  = detector.fingersUp(hand2)
            g2, c2    = classify(fingers2)
            cv2.putText(frame, f"Hand 2: {g2}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c2, 2)

    # ── UI overlay ─────────────────────────────────────────────────────────────
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 80), (20, 20, 20), -1)
    cv2.putText(frame, f"Gesture: {gesture}", (15, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.putText(frame, f"Hand: {hand_info}", (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)
    cv2.putText(frame, f"FPS: {fps}", (w - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100,220,255), 2)

    cv2.imshow("Hand Gesture Recognition - AI Lab Engine", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Session ended.")
