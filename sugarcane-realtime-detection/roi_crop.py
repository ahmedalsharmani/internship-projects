import cv2
import numpy as np

def crop_leaf_roi(frame, pad=20, min_area_ratio=0.02):
    """
    Tries to crop only the leaf region.
    Returns: (roi, bbox)
      - roi: cropped image (or None if failed)
      - bbox: (x1,y1,x2,y2) for drawing (or None)
    """
    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Green-ish range (starting point)
    lower = np.array([25, 40, 40])
    upper = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < (min_area_ratio * w * h):
        return None, None

    x, y, bw, bh = cv2.boundingRect(cnt)

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    roi = frame[y1:y2, x1:x2].copy()
    return roi, (x1, y1, x2, y2)


def center_crop(frame, crop_ratio=0.75):
    """Fallback crop if leaf ROI fails."""
    h, w = frame.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    return frame[y1:y1+ch, x1:x1+cw]
