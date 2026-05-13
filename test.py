import os
import sys
import math

try:
    import cv2
    from cvzone.HandTrackingModule import HandDetector
    from cvzone.ClassificationModule import Classifier
    import numpy as np
except ImportError as exc:
    print("Missing required module:", exc)
    print("Install dependencies with: python -m pip install opencv-python cvzone numpy")
    sys.exit(1)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera. Check camera connection and permissions.")
script_dir = os.path.dirname(os.path.abspath(__file__))
model_folder = os.path.join(script_dir, "Model")
model_h5 = os.path.join(model_folder, "keras_model.h5")
labels_txt = os.path.join(model_folder, "labels.txt")

os.makedirs(model_folder, exist_ok=True)

if not os.path.exists(model_h5) or not os.path.exists(labels_txt):
    print("Model files not found. Please place the files in the Model folder:")
    print(f"  {model_h5}")
    print(f"  {labels_txt}")
    cap.release()
    cv2.destroyAllWindows()
    sys.exit(1)


detector = HandDetector(maxHands=1)
classifier = Classifier(model_h5, labels_txt)
offset = 20
imgSize = 300

labels = ["Thank you","Yes","hello","ok","please","no"]


while True:
    success, img = cap.read()
    if not success or img is None:
        print("Failed to read frame from camera. Exiting...")
        break

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        x1 = max(x - offset, 0)
        y1 = max(y - offset, 0)
        x2 = min(x + w + offset, img.shape[1])
        y2 = min(y + h + offset, img.shape[0])

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size == 0 or w == 0 or h == 0:
            cv2.putText(imgOutput, 'Invalid crop, adjust hand position', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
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

            prediction, index = classifier.getPrediction(imgWhite, draw=False)
            label = labels[index] if 0 <= index < len(labels) else "Unknown"

            cv2.rectangle(imgOutput, (x1, y1 - 70), (x1 + 400, y1), (0, 255, 0), cv2.FILLED)
            cv2.putText(imgOutput, label, (x1 + 10, y1 - 20), cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 0, 0), 2)
            cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.imshow('ImageCrop', imgCrop)
            cv2.imshow('ImageWhite', imgWhite)
    else:
        cv2.putText(imgOutput, 'No hand detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow('Image', imgOutput)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
