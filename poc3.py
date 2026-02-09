import cv2

cap = cv2.VideoCapture(2)  # OBS Virtual Camera is usually index 0

if not cap.isOpened():
    raise RuntimeError("Could not open OBS Virtual Camera")

# Ask for 1920x1080 (OBS already provides it, but this doesn't hurt)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    cv2.imshow("OBS Virtual Camera 1920x1080", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
