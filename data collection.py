import os
import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Check camera connection and permissions.")

folder = r"C:\Users\Nitin Rawat\OneDrive\Desktop\sign language detector\data\ thank you"
os.makedirs(folder, exist_ok=True)

detector = HandDetector(maxHands=1)
offset = 20
imgSize = 300
counter = 0

print("Press 's' to save, 'q' to quit.")

while True:
    success, img = cap.read()
    if not success or img is None:
        print("Failed to read frame from camera. Exiting...")
        break

    hands, img = detector.findHands(img)
    imgShow = img.copy()
    imgWhite = None

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        x1 = max(x - offset, 0)
        y1 = max(y - offset, 0)
        x2 = min(x + w + offset, img.shape[1])
        y2 = min(y + h + offset, img.shape[0])

        imgCrop = img[y1:y2, x1:x2]
        imgCropShape = imgCrop.shape

        if imgCropShape[0] > 0 and imgCropShape[1] > 0 and w > 0 and h > 0:
            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
            aspectRatio = h / w

            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            cv2.imshow('ImageCrop', imgCrop)
            cv2.imshow('ImageWhite', imgWhite)
        else:
            cv2.putText(imgShow, 'Invalid crop, adjust hand position', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.putText(imgShow, 'No hand detected', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(imgShow, "Press 's' to save, 'q' to quit", (10, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow('Image', imgShow)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s') and imgWhite is not None:
        counter += 1
        filename = os.path.join(folder, f'Image_{int(time.time() * 1000)}.jpg')
        cv2.imwrite(filename, imgWhite)
        print(f"Saved {counter}: {filename}")

cap.release()
cv2.destroyAllWindows()