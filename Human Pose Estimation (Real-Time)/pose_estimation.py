"""
Human Pose Estimation (Real-Time)
Project: AI Lab Engine
Intern: Ahmed Alsharmani | PRN: 22070126137
Organization: AIR GURUJI INTERNATIONAL

Uses: MediaPipe Pose + OpenCV
Run:  conda activate gesture
      python pose_estimation.py

FEATURES:
  - Detects 33 body landmarks in real time
  - Draws full body skeleton with color-coded connections
  - Calculates joint angles (elbow, knee, shoulder)
  - Classifies basic poses (Standing, Sitting, Arms Raised, T-Pose)
  - FPS counter and landmark confidence display
"""

import cv2
import time
import numpy as np
import mediapipe as mp

# ── MediaPipe Setup ────────────────────────────────────────────────────────────
mp_pose    = mp.solutions.pose
mp_draw    = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# ── Landmark indices (MediaPipe Pose) ──────────────────────────────────────────
LM = mp_pose.PoseLandmark

# Key landmarks for angle calculation
JOINTS = {
    "Left Elbow":    (LM.LEFT_SHOULDER,  LM.LEFT_ELBOW,   LM.LEFT_WRIST),
    "Right Elbow":   (LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW,  LM.RIGHT_WRIST),
    "Left Knee":     (LM.LEFT_HIP,       LM.LEFT_KNEE,    LM.LEFT_ANKLE),
    "Right Knee":    (LM.RIGHT_HIP,      LM.RIGHT_KNEE,   LM.RIGHT_ANKLE),
    "Left Shoulder": (LM.LEFT_ELBOW,     LM.LEFT_SHOULDER, LM.LEFT_HIP),
    "Right Shoulder":(LM.RIGHT_ELBOW,    LM.RIGHT_SHOULDER,LM.RIGHT_HIP),
}

# ── Angle Calculation ──────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    """Calculate angle at point b given three points a, b, c."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    angle  = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return round(angle, 1)


def get_landmark_coords(landmarks, idx, w, h):
    lm = landmarks[idx.value]
    return (int(lm.x * w), int(lm.y * h))


def get_landmark_xy(landmarks, idx):
    lm = landmarks[idx.value]
    return [lm.x, lm.y]


# ── Pose Classification ────────────────────────────────────────────────────────
def classify_pose(landmarks, angles):
    """Classify basic human pose from landmark positions and angles."""
    try:
        # Get key Y positions (normalized 0-1)
        nose      = landmarks[LM.NOSE.value]
        l_hip     = landmarks[LM.LEFT_HIP.value]
        r_hip     = landmarks[LM.RIGHT_HIP.value]
        l_knee    = landmarks[LM.LEFT_KNEE.value]
        r_knee    = landmarks[LM.RIGHT_KNEE.value]
        l_ankle   = landmarks[LM.LEFT_ANKLE.value]
        r_ankle   = landmarks[LM.RIGHT_ANKLE.value]
        l_wrist   = landmarks[LM.LEFT_WRIST.value]
        r_wrist   = landmarks[LM.RIGHT_WRIST.value]
        l_shoulder= landmarks[LM.LEFT_SHOULDER.value]
        r_shoulder= landmarks[LM.RIGHT_SHOULDER.value]

        hip_y     = (l_hip.y + r_hip.y) / 2
        knee_y    = (l_knee.y + r_knee.y) / 2
        ankle_y   = (l_ankle.y + r_ankle.y) / 2
        wrist_y   = (l_wrist.y + r_wrist.y) / 2
        shoulder_y= (l_shoulder.y + r_shoulder.y) / 2
        wrist_x_l = l_wrist.x
        wrist_x_r = r_wrist.x
        shoulder_x_l = l_shoulder.x
        shoulder_x_r = r_shoulder.x

        left_knee_ang  = angles.get("Left Knee", 180)
        right_knee_ang = angles.get("Right Knee", 180)
        left_elbow_ang = angles.get("Left Elbow", 180)
        right_elbow_ang= angles.get("Right Elbow", 180)
        left_sh_ang    = angles.get("Left Shoulder", 180)
        right_sh_ang   = angles.get("Right Shoulder", 180)

        avg_knee_angle = (left_knee_ang + right_knee_ang) / 2

        # T-Pose: both arms extended horizontally
        if (left_sh_ang > 70 and right_sh_ang > 70 and
            left_elbow_ang > 150 and right_elbow_ang > 150):
            return "T-Pose", (0, 200, 255)

        # Arms Raised: wrists above shoulders
        if wrist_y < shoulder_y - 0.05:
            return "Arms Raised", (255, 165, 0)

        # Sitting: knees bent significantly
        if avg_knee_angle < 120 and hip_y < knee_y:
            return "Sitting", (0, 255, 255)

        # Standing: legs mostly straight
        if avg_knee_angle > 150:
            return "Standing", (0, 255, 0)

        return "Moving", (200, 200, 200)

    except Exception:
        return "Detecting...", (180, 180, 180)


# ── Draw Angles on Frame ───────────────────────────────────────────────────────
def draw_angles(frame, landmarks, angles, w, h):
    joint_positions = {
        "Left Elbow":     get_landmark_coords(landmarks, LM.LEFT_ELBOW,    w, h),
        "Right Elbow":    get_landmark_coords(landmarks, LM.RIGHT_ELBOW,   w, h),
        "Left Knee":      get_landmark_coords(landmarks, LM.LEFT_KNEE,     w, h),
        "Right Knee":     get_landmark_coords(landmarks, LM.RIGHT_KNEE,    w, h),
        "Left Shoulder":  get_landmark_coords(landmarks, LM.LEFT_SHOULDER, w, h),
        "Right Shoulder": get_landmark_coords(landmarks, LM.RIGHT_SHOULDER,w, h),
    }
    for joint, angle in angles.items():
        pos = joint_positions.get(joint)
        if pos:
            cv2.putText(frame, f"{int(angle)}°", (pos[0]-15, pos[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)


# ── Draw UI ────────────────────────────────────────────────────────────────────
def draw_ui(frame, fps, pose_label, pose_color, landmark_count):
    h, w = frame.shape[:2]

    # Top banner
    cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.putText(frame, "Human Pose Estimation - AI Lab Engine",
                (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)
    cv2.putText(frame, f"FPS: {fps}", (w - 110, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 255), 2)

    # Bottom bar
    cv2.rectangle(frame, (0, h - 55), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, f"Pose: {pose_label}", (12, h - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, pose_color, 2)
    cv2.putText(frame, f"Landmarks: {landmark_count}/33",
                (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, "Q: quit",
                (w - 100, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Human Pose Estimation - AI Lab Engine")
    print("  Ahmed Alsharmani | PRN: 22070126137")
    print("=" * 55)
    print("  Stand in front of camera — full body visible")
    print("  Poses: Standing, Sitting, Arms Raised, T-Pose")
    print("  Q = Quit")
    print("=" * 55)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()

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
        results = pose.process(rgb)

        pose_label     = "No Person Detected"
        pose_color     = (180, 180, 180)
        landmark_count = 0
        angles         = {}

        if results.pose_landmarks:
            landmarks      = results.pose_landmarks.landmark
            landmark_count = sum(1 for lm in landmarks if lm.visibility > 0.5)

            # Draw skeleton
            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_styles.get_default_pose_landmarks_style()
            )

            # Calculate joint angles
            for joint_name, (a_idx, b_idx, c_idx) in JOINTS.items():
                try:
                    a = get_landmark_xy(landmarks, a_idx)
                    b = get_landmark_xy(landmarks, b_idx)
                    c = get_landmark_xy(landmarks, c_idx)
                    angles[joint_name] = calculate_angle(a, b, c)
                except Exception:
                    pass

            # Draw angles
            draw_angles(frame, landmarks, angles, w, h)

            # Classify pose
            pose_label, pose_color = classify_pose(landmarks, angles)

        draw_ui(frame, fps, pose_label, pose_color, landmark_count)
        cv2.imshow("Human Pose Estimation - AI Lab Engine", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    main()
