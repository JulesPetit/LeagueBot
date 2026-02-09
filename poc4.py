import cv2
import json
import math

# ---------- config ----------
CAM_INDEX = 2          # OBS Virtual Camera usually 0 (change if needed)
WIN_NAME = "LeagueBot"
HANDLE_R = 10          # corner handle radius (pixels)
MIN_W, MIN_H = 20, 20  # minimum box size
# --------------------------

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAM_INDEX}")

# Ask for 1920x1080 (OBS already provides it, but this doesn't hurt)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)


# Each ROI is (x1, y1, x2, y2) in pixels
rois = {"blue_kills": None, "red_kills": None}
selected = "blue_kills"

mode = None  # None | "drawing" | "moving" | "resizing"
drag_start = None
move_offset = None
resize_corner = None  # 0..3 for TL,TR,BR,BL

latest_frame = None

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def norm_rect(r):
    x1, y1, x2, y2 = r
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return (x1, y1, x2, y2)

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
    # corner handles
    for (cx, cy) in corners(r):
        cv2.circle(frame, (cx, cy), HANDLE_R, color, 2)
    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def on_mouse(event, x, y, flags, param):
    global mode, drag_start, move_offset, resize_corner, rois

    r = rois[selected]

    if event == cv2.EVENT_LBUTTONDOWN:
        # If we are in drawing mode, start rect at click
        if mode == "drawing":
            drag_start = (x, y)
            rois[selected] = (x, y, x, y)
            return

        # Otherwise: if ROI exists, decide move/resize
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
        if r is None:
            return

        if mode == "drawing" and drag_start is not None:
            x0, y0 = drag_start
            rois[selected] = (x0, y0, x, y)
            return

        if mode == "moving" and move_offset is not None:
            ox, oy, w, h = move_offset
            nx1, ny1 = x - ox, y - oy
            rois[selected] = (nx1, ny1, nx1 + w, ny1 + h)
            return

        if mode == "resizing" and resize_corner is not None:
            x1, y1, x2, y2 = norm_rect(r)
            # corners: TL(0), TR(1), BR(2), BL(3)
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
            # finish drawing (enforce min size)
            if rois[selected] is not None:
                x1, y1, x2, y2 = norm_rect(rois[selected])
                if (x2 - x1) < MIN_W: x2 = x1 + MIN_W
                if (y2 - y1) < MIN_H: y2 = y1 + MIN_H
                rois[selected] = (x1, y1, x2, y2)
            drag_start = None
            mode = None
            return

        if mode in ("moving", "resizing"):
            # normalize / enforce min size
            if rois[selected] is not None:
                x1, y1, x2, y2 = norm_rect(rois[selected])
                if (x2 - x1) < MIN_W: x2 = x1 + MIN_W
                if (y2 - y1) < MIN_H: y2 = y1 + MIN_H
                rois[selected] = (x1, y1, x2, y2)
            mode = None
            move_offset = None
            resize_corner = None
            return

def save_rois(path, frame_w, frame_h):
    out = {}
    for k, r in rois.items():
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
    print(f"Saved to {path}:\n{json.dumps(out, indent=2)}")

cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(WIN_NAME, on_mouse)

print("Controls: 1=blue box, 2=red box, n=new box, s=save, esc=quit")

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    latest_frame = frame
    h, w = frame.shape[:2]

    # Clamp ROIs to frame bounds each frame
    for k in rois:
        if rois[k] is None:
            continue
        x1, y1, x2, y2 = norm_rect(rois[k])
        x1 = clamp(x1, 0, w - 1); x2 = clamp(x2, 0, w - 1)
        y1 = clamp(y1, 0, h - 1); y2 = clamp(y2, 0, h - 1)
        rois[k] = (x1, y1, x2, y2)

    # Draw both ROIs
    draw_roi(frame, rois["blue_kills"], (255, 200, 0),  "Blue kills")
    draw_roi(frame, rois["red_kills"],  (0, 200, 255),  "Red kills")

    # Show selection + mode
    status = f"selected={selected}  mode={mode or 'idle'}"
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

    cv2.imshow(WIN_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break
    elif key == ord("1"):
        selected = "blue_kills"
        mode = None
    elif key == ord("2"):
        selected = "red_kills"
        mode = None
    elif key == ord("n"):
        # start drawing a new box for selected
        mode = "drawing"
        drag_start = None
        rois[selected] = None
    elif key == ord("s"):
        save_rois("rois.json", w, h)

cap.release()
cv2.destroyAllWindows()
