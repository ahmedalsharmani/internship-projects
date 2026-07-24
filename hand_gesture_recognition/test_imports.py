import sys
print("Python:", sys.executable)
try:
    import cvzone
    print("cvzone:", cvzone.__version__)
    from cvzone.HandTrackingModule import HandDetector
    print("HandDetector: OK")
except Exception as e:
    print("cvzone error:", e)

try:
    import cv2
    print("opencv:", cv2.__version__)
except Exception as e:
    print("cv2 error:", e)

try:
    import numpy
    print("numpy:", numpy.__version__)
except Exception as e:
    print("numpy error:", e)
