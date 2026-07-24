import cv2

def main():
    cap = cv2.VideoCapture(0)  # try 0 first
    if not cap.isOpened():
        print("❌ Could not open camera index 0.")
        print("Try changing VideoCapture(0) to VideoCapture(1) or (2).")
        return

    print("✅ Camera opened. Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ Failed to read frame.")
            break

        cv2.imshow("Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
