import cv2
import numpy as np

GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)

face_net = cv2.dnn.readNetFromTensorflow(
    "models/opencv_face_detector_uint8.pb",
    "models/opencv_face_detector.pbtxt"
)

image_path = "static/uploads/test.jpg"
img = cv2.imread(image_path)
if img is None:
    print("Image not found! Check the path!")
    exit()

h, w = img.shape[:2]

blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104, 117, 123], swapRB=False)
face_net.setInput(blob)
detections = face_net.forward()

for i in range(detections.shape[2]):
    conf = detections[0, 0, i, 2]
    if conf > 0.7:
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        face_img = img[y1:y2, x1:x2]

        blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
        gender_net.setInput(blob)
        preds = gender_net.forward()[0]
        gender = ['Male', 'Female'][preds.argmax()]
        confidence = preds.max()

        print(f"{image_path}: Detected Gender -> {gender}, Confidence -> {confidence}")
