import cv2
import numpy as np

# Paths to your gender model
GENDER_PROTO = "models/gender_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

# Load gender detection model
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)

# Loop through all detected faces
face_files = ["static/uploads/debug_face_0.jpg", "static/uploads/debug_face_1.jpg"]  # Add more if needed

for face_path in face_files:
    img = cv2.imread(face_path)
    if img is None:
        print(f"Face image not found: {face_path}")
        continue

    blob = cv2.dnn.blobFromImage(
        img,
        scalefactor=1.0,
        size=(227, 227),
        mean=(78.4263377603, 87.7689143744, 114.895847746),
        swapRB=False
    )

    gender_net.setInput(blob)
    preds = gender_net.forward()[0]
    predicted_gender = ['Male', 'Female'][preds.argmax()]
    confidence = preds.max()

    print(f"{face_path}: Detected Gender -> {predicted_gender}, Confidence -> {confidence:.2f}")
