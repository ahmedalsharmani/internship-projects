import cv2

cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows
if not cap.isOpened():
    raise RuntimeError("Camera not opened. Try changing index to 1, 2, ...")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    cv2.imshow("Camera Test - press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
