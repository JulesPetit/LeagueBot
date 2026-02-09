import os
import json
import time
from collections import deque

import cv2
import numpy as np
import pytesseract

# If on Windows and tesseract isn't in PATH, set this:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =======================
# Config
# =======================
CAM_INDEX = 2  # OBS Virtual Camera (change if needed)
WIN_NAME = "LeagueBot"
ROIS_PATH = "rois.json"

TARGET_KEYS = ["blue_kills", "red_kills"]

HANDLE_R = 10
MIN_W, MIN_H = 18, 18

# OCR tuning
OCR_EVERY_N_FRAMES = 2          # OCR every N frames (lower = more CPU)
UPSCALE = 3                      # enlarge ROI before OCR
# =======================


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def norm_rect(r):
    """Ensure (x1,y1,x2,y2) with x1<x2, y1<y2."""
    x1, y1, x2, y2 = r
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return (int(x1), int(y1), int(x2), int(y2))


def rect_contains(r, x, y):
    x1, y1, x2, y2 = norm_rect(r)
    return x1 <= x <= x2 and y1 <= y <= y2


def corners(r):
    x1, y1, x2, y2 = norm_rect(r)
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]  # TL,TR,BR,BL


def hit_corner(r, x, y):
    for i, (cx, cy) in enumerate(corners(r)):
        if (x - cx) ** 2 + (y - cy) ** 2 <= HANDLE_R ** 2:
            return i
    return None


def draw_roi(frame, r, color, label):
    if r is None:
        return
    x1, y1, x2, y2 = norm_rect(r)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for (cx, cy) in corners(r):
        cv2.circle(frame, (cx, cy), HANDLE_R, color, 2)
    cv2.putText(
        frame, label, (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA
    )


def preprocess_for_ocr(roi_bgr: np.ndarray) -> np.ndarray:
    """High-contrast preprocessing for small HUD digits."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(
        gray,
        (gray.shape[1] * UPSCALE, gray.shape[0] * UPSCALE),
        interpolation=cv2.INTER_LINEAR
    )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 7
    )
    return thr


def ocr_digits_int(roi_bgr: np.ndarray):
    """Return int from ROI, or None if unreadable."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None

    img = preprocess_for_ocr(roi_bgr)
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    txt = pytesseract.image_to_string(img, config=config).strip()
    digits = "".join(ch for ch in txt if ch.isdigit())
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def save_rois(path, rois_px, frame_w, frame_h):
    """Save both px and normalized coords."""
    out = {}
    for k in TARGET_KEYS:
        r = rois_px.get(k)
        if r is None:
            out[k] = None
            continue
        x1, y1, x2, y2 = norm_rect(r)
        out[k] = {
            "px": [int(x1), int(y1), int(x2), int(y2)],
            "norm": [x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h],
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {path}")


def load_rois(path):
    """Load rois.json if it exists. Returns dict with optional 'px' and/or 'norm' per key."""
    if not os.path.exists(path):
        return {k: None for k in TARGET_KEYS}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return {k: None for k in TARGET_KEYS}

    loaded = {}
    for k in TARGET_KEYS:
        v = data.get(k)
        if v is None:
            loaded[k] = None
        elif isinstance(v, dict):
            loaded[k] = v
        elif isinstance(v, list) and len(v) == 4:
            # backward-compat: raw px list
            loaded[k] = {"px": v}
        else:
            loaded[k] = None

    print(f"Loaded {path}")
    return loaded


def rois_to_px(loaded, frame_w, frame_h):
    """Convert loaded rois (dict with px/norm) into pixel rects for current frame size."""
    rois_px = {k: None for k in TARGET_KEYS}
    for k in TARGET_KEYS:
        v = loaded.get(k)
        if v is None:
            continue
        if isinstance(v, dict) and "norm" in v and v["norm"] is not None:
            nx1, ny1, nx2, ny2 = v["norm"]
            rois_px[k] = (
                int(nx1 * frame_w), int(ny1 * frame_h),
                int(nx2 * frame_w), int(ny2 * frame_h)
            )
        elif isinstance(v, dict) and "px" in v and v["px"] is not None:
            x1, y1, x2, y2 = v["px"]
            rois_px[k] = (int(x1), int(y1), int(x2), int(y2))
    return rois_px


# =======================
# Main
# =======================
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Load ROIs (we’ll convert to pixels once we know frame size)
loaded_rois = load_rois(ROIS_PATH)
rois = {k: None for k in TARGET_KEYS}

selected = "blue_kills"
mode = None  # None | "drawing" | "moving" | "resizing"
drag_start = None
move_offset = None
resize_corner = None

# Live OCR results + smoothing
last_value = {k: None for k in TARGET_KEYS}
recent_values = {k: deque(maxlen=5) for k in TARGET_KEYS}
frame_idx = 0

# One-time: wait for first frame to set dimensions and apply loaded ROIs
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not read first frame from camera")

h, w = frame.shape[:2]
rois = rois_to_px(loaded_rois, w, h)

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

def on_mouse(event, x, y, flags, param):
    nonlocal_vars = None  # just to make it obvious we mutate outer vars
    global mode, drag_start, move_offset, resize_corner, rois, selected

    r = rois[selected]

    if event == cv2.EVENT_LBUTTONDOWN:
        if mode == "drawing":
            drag_start = (x, y)
            rois[selected] = (x, y, x, y)
            return

        if r is not None:
            c = hit_corner(r, x, y)
            if c is not None:
                mode = "resizing"
                resize_corner = c
                return
            if rect_contains(r, x, y):
                mode = "moving"
                x1, y1, x2, y2 = norm_rect(r)
                move_offset = (x - x1, y - y1, x2 - x1, y2 - y1)
                return

    elif event == cv2.EVENT_MOUSEMOVE:
        if mode == "drawing" and drag_start is not None:
            x0, y0 = drag_start
            rois[selected] = (x0, y0, x, y)
            return

        if r is None:
            return

        if mode == "moving" and move_offset is not None:
            ox, oy, ww, hh = move_offset
            nx1, ny1 = x - ox, y - oy
            rois[selected] = (nx1, ny1, nx1 + ww, ny1 + hh)
            return

        if mode == "resizing" and resize_corner is not None:
            x1, y1, x2, y2 = norm_rect(r)
            if resize_corner == 0:   # TL
                rois[selected] = (x, y, x2, y2)
            elif resize_corner == 1: # TR
                rois[selected] = (x1, y, x, y2)
            elif resize_corner == 2: # BR
                rois[selected] = (x1, y1, x, y)
            elif resize_corner == 3: # BL
                rois[selected] = (x, y1, x2, y)
            return

    elif event == cv2.EVENT_LBUTTONUP:
        if mode == "drawing":
            if rois[selected] is not None:
                x1, y1, x2, y2 = norm_rect(rois[selected])
                if (x2 - x1) < MIN_W: x2 = x1 + MIN_W
                if (y2 - y1) < MIN_H: y2 = y1 + MIN_H
                rois[selected] = (x1, y1, x2, y2)
            drag_start = None
            mode = None
            return

        if mode in ("moving", "resizing"):
            if rois[selected] is not None:
                x1, y1, x2, y2 = norm_rect(rois[selected])
                if (x2 - x1) < MIN_W: x2 = x1 + MIN_W
                if (y2 - y1) < MIN_H: y2 = y1 + MIN_H
                rois[selected] = (x1, y1, x2, y2)
            mode = None
            move_offset = None
            resize_corner = None
            return

cv2.setMouseCallback(WIN_NAME, on_mouse)

print("Controls: 1=blue, 2=red, n=new box, s=save, esc=quit")

# Put back the first frame into loop processing by setting frame as current
current_frame = frame

while True:
    if current_frame is None:
        ret, current_frame = cap.read()
        if not ret:
            continue

    frame = current_frame
    current_frame = None

    h, w = frame.shape[:2]
    frame_idx += 1

    # Clamp ROIs into bounds
    for k in TARGET_KEYS:
        if rois[k] is None:
            continue
        x1, y1, x2, y2 = norm_rect(rois[k])
        x1 = clamp(x1, 0, w - 1); x2 = clamp(x2, 0, w - 1)
        y1 = clamp(y1, 0, h - 1); y2 = clamp(y2, 0, h - 1)
        rois[k] = (x1, y1, x2, y2)

    # Live OCR: as soon as ROI exists, it will be read
    if frame_idx % OCR_EVERY_N_FRAMES == 0:
        for k in TARGET_KEYS:
            r = rois[k]
            if r is None:
                continue
            x1, y1, x2, y2 = norm_rect(r)
            roi = frame[y1:y2, x1:x2]
            val = ocr_digits_int(roi)

            # Smooth: only accept values that appear repeatedly
            if val is not None:
                recent_values[k].append(val)
                # use median of recent
                med = int(np.median(np.array(recent_values[k], dtype=np.int32)))
                if med != last_value[k]:
                    last_value[k] = med
                    # optional: print changes
                    print(f"{k} -> {med}")

    # Draw boxes + readings
    draw_roi(frame, rois["blue_kills"], (255, 200, 0), "Blue kills")
    draw_roi(frame, rois["red_kills"],  (0, 200, 255), "Red kills")

    # Overlay readings near boxes
    for k, color in [("blue_kills", (255, 200, 0)), ("red_kills", (0, 200, 255))]:
        r = rois[k]
        if r is None:
            continue
        x1, y1, x2, y2 = norm_rect(r)
        txt = f"{k}: {last_value[k] if last_value[k] is not None else '?'}"
        cv2.putText(frame, txt, (x1, y2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    status = f"selected={selected}  mode={mode or 'idle'}  (OCR reads as soon as ROI exists)"
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow(WIN_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    elif key == ord("1"):
        selected = "blue_kills"
        mode = None
    elif key == ord("2"):
        selected = "red_kills"
        mode = None
    elif key == ord("n"):
        mode = "drawing"
        drag_start = None
        rois[selected] = None
        recent_values[selected].clear()
        last_value[selected] = None
    elif key == ord("s"):
        save_rois(ROIS_PATH, rois, w, h)

cap.release()
cv2.destroyAllWindows()
