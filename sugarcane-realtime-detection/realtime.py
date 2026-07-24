import json
import time
from collections import deque
import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ✅ ROI crop helpers
from roi_crop import crop_leaf_roi, center_crop


# --------------------
# Settings
# --------------------
CAMERA_INDEX = 0
IMG_SIZE = (224, 224)

MAIN_MODEL_PATH = "models/sugarcane_efficientnet.keras"
LABELS_PATH = "models/class_names.json"

# Specialist binary model: sigmoid -> p(Yellow)
YR_MODEL_PATH = "models/yellow_vs_redrot.keras"

CONF_THRESHOLD = 0.55
SMOOTH_N = 7
PRED_EVERY = 2

# When to call specialist?
USE_SPECIALIST = True
SPECIALIST_MIN_MAIN_CONF = 0.80
SPECIALIST_TRIGGER_MAX_CONF = 0.70

# ROI options
ROI_PAD = 20
ROI_DRAW_BOX = True
ROI_FALLBACK_CENTER_CROP_RATIO = 0.75

# Optional saving
SAVE_LOW_CONF = False
SAVE_DIR = "saved_frames"
LOW_CONF_SAVE_THRESHOLD = 0.45

# Side panel UI
PANEL_W = 560
PANEL_ALPHA = 0.78


# --------------------
# ✅ Friendly display names
# --------------------
# Your model labels (must match class_names.json) -> display text
DISPLAY_LABEL = {
    "Healthy": "Healthy leaf",
    "Rust": "Rust disease",
    "Mosaic": "Mosaic disease",
    "RedRot": "RedRot disease",
    "Yellow": "Yellow leaf disease",   # ✅ requested
}

# Specialist outputs are also model labels, so they map here too.


# --------------------
# ✅ Farmer advice (keys are MODEL labels, not display labels)
# --------------------
ADVICE = {
    "Healthy": [
        "Leaf looks healthy.",
        "Keep regular scouting and balanced fertilization/irrigation."
    ],
    "Rust": [
        "Remove heavily infected leaves.",
        "Improve airflow (avoid dense canopy) and avoid overhead irrigation.",
        "If severe, apply a recommended fungicide per local guidance."
    ],
    "Mosaic": [
        "Rogue/remove infected plants early (often viral).",
        "Control insect vectors (e.g., aphids) and sanitize tools.",
        "Use clean planting material / resistant varieties if available."
    ],
    "RedRot": [
        "Isolate area and remove severely infected plants.",
        "Improve drainage and avoid water-logging.",
        "Use disease-free seed cane and resistant varieties if possible."
    ],
    "Yellow": [
        "Yellowing can be disease or nutrient/water stress.",
        "Check nitrogen/iron deficiency and water stress; adjust management.",
        "If spreading, remove worst leaves and consult local agronomist."
    ],
}

UNCERTAIN_ADVICE = [
    "Move closer and capture the leaf clearly (good lighting).",
    "If symptoms persist, consult an agronomist/field expert."
]


# --------------------
# ✅ Label color theme (BGR for OpenCV)
# --------------------
LABEL_COLORS = {
    "Healthy": (0, 200, 0),       # green
    "Rust": (0, 165, 255),        # orange
    "Mosaic": (255, 255, 0),      # cyan/yellowish
    "RedRot": (0, 0, 255),        # red
    "Yellow": (0, 255, 255),      # yellow
    "Uncertain": (255, 255, 255)  # white
}


def load_class_names(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_frame(frame_bgr):
    """BGR -> RGB -> resize -> EfficientNet preprocess -> (1,H,W,3)"""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(frame_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = np.expand_dims(x, axis=0)
    return x


def top2(probs, class_names):
    idxs = np.argsort(probs)[::-1][:2]
    return [(class_names[i], float(probs[i])) for i in idxs]


def specialist_yellow_redrot(yr_model, frame_bgr_roi):
    """sigmoid output = p(Yellow)"""
    x = preprocess_frame(frame_bgr_roi)
    p_yellow = float(yr_model.predict(x, verbose=0)[0][0])
    if p_yellow >= 0.5:
        return "Yellow", p_yellow
    else:
        return "RedRot", 1.0 - p_yellow


# ---------------------------
# ✅ Pixel-accurate word wrap
# ---------------------------
def wrap_text_to_width(text, font, font_scale, thickness, max_width_px):
    words = text.split()
    if not words:
        return [""]

    lines = []
    cur = words[0]
    for w in words[1:]:
        test = cur + " " + w
        (tw, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if tw <= max_width_px:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def draw_wrapped_lines(img, x, y, lines, font, font_scale, color, thickness, line_gap=22, max_lines=None):
    count = 0
    for line in lines:
        if max_lines is not None and count >= max_lines:
            break
        cv2.putText(img, line, (x, y), font, font_scale, color, thickness)
        y += line_gap
        count += 1
    return y


def bulletize(lines):
    out = []
    for s in lines:
        s = s.strip()
        if not s:
            continue
        out.append("• " + s)
    return out


def get_title_color(model_label, is_uncertain):
    if is_uncertain:
        return LABEL_COLORS["Uncertain"]
    return LABEL_COLORS.get(model_label, (255, 255, 255))


def display_name(model_label: str) -> str:
    return DISPLAY_LABEL.get(model_label, model_label)


def draw_color_bar(img, x, y, w, h, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)


def draw_bold_text(img, text, org, font, font_scale, color, thickness=2):
    """
    Fake-bold by drawing twice with 1px shift.
    """
    x, y = org
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness)
    cv2.putText(img, text, (x + 1, y), font, font_scale, color, thickness)


def draw_side_panel(frame, title_text, line2, line3, warning, advice_lines,
                    model_label_for_color, is_uncertain,
                    panel_w=PANEL_W, alpha=PANEL_ALPHA):
    """
    Right-side panel UI:
    - colored bar
    - bold colored title
    - wrapped text (no cut-off)
    - bullets for advice
    """
    h, w = frame.shape[:2]
    out = np.zeros((h, w + panel_w, 3), dtype=np.uint8)
    out[:, :w] = frame

    # panel background
    panel = out[:, w:]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, panel, 1 - alpha, 0, panel)

    font = cv2.FONT_HERSHEY_SIMPLEX
    xpad = 18
    y = 40
    max_text_w = panel_w - (xpad * 2)

    title_color = get_title_color(model_label_for_color, is_uncertain)

    # colored bar (top)
    draw_color_bar(out, w, 0, panel_w, 10, title_color)

    # title (bold + wrapped)
    title_lines = wrap_text_to_width(title_text, font, 0.92, 2, max_text_w)
    for i, tl in enumerate(title_lines[:2]):
        draw_bold_text(out, tl, (w + xpad, y), font, 0.92, title_color, thickness=2)
        y += 36
    y += 6

    # 2nd line
    if line2:
        y = draw_wrapped_lines(
            out, w + xpad, y,
            wrap_text_to_width(line2, font, 0.72, 2, max_text_w),
            font, 0.72, (220, 220, 220), 2,
            line_gap=28, max_lines=2
        )
        y += 6

    # fps line
    y = draw_wrapped_lines(
        out, w + xpad, y,
        wrap_text_to_width(line3, font, 0.62, 1, max_text_w),
        font, 0.62, (200, 200, 200), 1,
        line_gap=24, max_lines=2
    )
    y += 12

    # Warning
    if warning:
        warn_lines = wrap_text_to_width(warning, font, 0.64, 2, max_text_w)
        y = draw_wrapped_lines(out, w + xpad, y, warn_lines, font, 0.64, (255, 255, 255), 2, line_gap=26)
        y += 8

    # separator
    cv2.line(out, (w + xpad, y), (w + panel_w - xpad, y), (80, 80, 80), 1)
    y += 30

    # Advice title
    cv2.putText(out, "Advice:", (w + xpad, y), font, 0.76, title_color, 2)
    y += 30

    # Bulleted advice (wrap each bullet)
    advice_lines = bulletize(advice_lines)
    for adv in advice_lines[:14]:
        adv_wrapped = wrap_text_to_width(adv, font, 0.60, 1, max_text_w)
        y = draw_wrapped_lines(out, w + xpad, y, adv_wrapped, font, 0.60, (230, 230, 230), 1, line_gap=24)
        y += 6
        if y > h - 20:
            break

    return out


def main():
    print("✅ Running NEW code with Side Panel + Advice")

    print("TensorFlow:", tf.__version__)

    print("Loading MAIN model:", MAIN_MODEL_PATH)
    main_model = keras.models.load_model(MAIN_MODEL_PATH)

    class_names = load_class_names(LABELS_PATH)
    print("Classes:", class_names)

    # Load specialist
    yr_model = None
    if USE_SPECIALIST:
        if os.path.exists(YR_MODEL_PATH):
            print("Loading Yellow↔RedRot specialist:", YR_MODEL_PATH)
            yr_model = keras.models.load_model(YR_MODEL_PATH)
        else:
            print("⚠️ Specialist model not found, continuing without it:", YR_MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"❌ Could not open camera index {CAMERA_INDEX}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    buf = deque(maxlen=SMOOTH_N)

    prev_time = time.time()
    fps = 0.0
    frame_i = 0
    last_probs = None

    if SAVE_LOW_CONF:
        os.makedirs(SAVE_DIR, exist_ok=True)
        print(f"🧠 Saving low-confidence frames to: {SAVE_DIR}")

    print("✅ Real-time started. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("❌ Failed to read frame")
            break

        # FPS
        now = time.time()
        dt = now - prev_time
        prev_time = now
        fps = (1.0 / dt) if dt > 0 else fps

        frame_i += 1

        # ✅ ROI crop (leaf-only) for prediction
        roi, bbox = crop_leaf_roi(frame, pad=ROI_PAD)
        if roi is None:
            roi = center_crop(frame, crop_ratio=ROI_FALLBACK_CENTER_CROP_RATIO)
            bbox = None

        img_for_model = roi

        # Predict every PRED_EVERY frames
        if frame_i % PRED_EVERY == 0:
            x = preprocess_frame(img_for_model)
            probs = main_model.predict(x, verbose=0)[0]
            last_probs = probs
            buf.append(probs)

        # Smooth probabilities
        if len(buf) > 0:
            smooth_probs = np.mean(np.stack(buf, axis=0), axis=0)
        elif last_probs is not None:
            smooth_probs = last_probs
        else:
            smooth_probs = None

        # Defaults
        warning = ""
        title_text = "Predicting..."
        line2 = ""
        line3 = f"FPS: {fps:.1f} | smooth={SMOOTH_N} | pred_every={PRED_EVERY}"
        used_specialist = False

        advice_lines = []
        is_uncertain_ui = True
        color_label_for_ui = "Uncertain"

        if smooth_probs is not None:
            t2 = top2(smooth_probs, class_names)
            best_label, best_conf = t2[0]
            second_label, second_conf = t2[1]

            # Specialist logic (Yellow vs RedRot)
            if (
                yr_model is not None
                and best_conf < SPECIALIST_TRIGGER_MAX_CONF
                and best_conf < SPECIALIST_MIN_MAIN_CONF
                and set([best_label, second_label]) == set(["Yellow", "RedRot"])
            ):
                sp_label, sp_conf = specialist_yellow_redrot(yr_model, img_for_model)
                if sp_conf >= 0.60:
                    used_specialist = True
                    best_label, best_conf = sp_label, sp_conf

            # Build display strings (✅ disease wording + Yellow leaf)
            best_disp = display_name(best_label)
            second_disp = display_name(second_label)

            if best_conf < CONF_THRESHOLD:
                is_uncertain_ui = True
                color_label_for_ui = "Uncertain"
                title_text = f"Uncertain ({best_disp})  {best_conf*100:.1f}%"
                warning = "Low confidence: move closer / better lighting"
                advice_lines = UNCERTAIN_ADVICE
            else:
                is_uncertain_ui = False
                color_label_for_ui = best_label
                title_text = f"{best_disp}  {best_conf*100:.1f}%"
                advice_lines = ADVICE.get(best_label, [])

            line2 = f"2nd: {second_disp}  {second_conf*100:.1f}%"
            if used_specialist:
                line2 += "  | specialist used ✅"

            # Optional save
            if SAVE_LOW_CONF and best_conf < LOW_CONF_SAVE_THRESHOLD:
                ts = int(time.time() * 1000)
                safe_label = best_label.replace(" ", "_")
                filename = os.path.join(SAVE_DIR, f"lowconf_{ts}_{safe_label}_{best_conf:.2f}.jpg")
                cv2.imwrite(filename, img_for_model)

        # Draw ROI box on the display frame (optional)
        if ROI_DRAW_BOX and bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "ROI", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Side panel
        frame_show = draw_side_panel(
            frame,
            title_text=title_text,
            line2=line2,
            line3=line3,
            warning=warning,
            advice_lines=advice_lines,
            model_label_for_color=color_label_for_ui,
            is_uncertain=is_uncertain_ui,
            panel_w=PANEL_W,
            alpha=PANEL_ALPHA
        )

        cv2.imshow("Sugarcane Disease - Real Time", frame_show)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
