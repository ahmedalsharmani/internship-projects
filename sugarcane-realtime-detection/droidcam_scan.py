import cv2
import time

def try_index(i: int, seconds: int = 2) -> bool:
    cap = cv2.VideoCapture(i)
    if not cap.isOpened():
        return False

    t0 = time.time()
    ok_any = False
    while time.time() - t0 < seconds:
        ok, frame = cap.read()
        if ok and frame is not None:
            ok_any = True
            h, w = frame.shape[:2]
            print(f"✅ index {i}: got frame {w}x{h}")
            cv2.imshow(f"Camera index {i}", frame)
            cv2.waitKey(1)
            break

    cap.release()
    cv2.destroyAllWindows()
    return ok_any

def main():
    print("Scanning camera indices 0..5")
    for i in range(6):
        print(f"\nTrying index {i} ...")
        if try_index(i):
            print(f"🎯 Working camera index found: {i}")
        else:
            print(f"❌ index {i} not working")

if __name__ == "__main__":
    main()
