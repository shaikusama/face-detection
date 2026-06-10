import cv2
import face_recognition
import pickle
import numpy as np
from deepface import DeepFace

# Load trained face recognition data
with open("models/face_model.pkl", "rb") as f:
    data = pickle.load(f)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(
        rgb,
        face_locations
    )

    for face_encoding, face_location in zip(
        face_encodings,
        face_locations
    ):

        name = "Unknown"
        confidence = 0.0

        # Face Recognition
        if len(data["encodings"]) > 0:

            face_distances = face_recognition.face_distance(
                data["encodings"],
                face_encoding
            )

            best_match_index = np.argmin(face_distances)

            confidence = (
                1 - face_distances[best_match_index]
            ) * 100

            if face_distances[best_match_index] < 0.45:
                name = data["names"][best_match_index]

        # Gender Detection
        try:
            result = DeepFace.analyze(
                frame,
                actions=["gender"],
                enforce_detection=False,
                silent=True
            )

            gender = result[0]["dominant_gender"]

        except Exception:
            gender = "Unknown"

        top, right, bottom, left = face_location

        # Draw face box
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

        # Name
        cv2.putText(
            frame,
            f"Name: {name}",
            (left, top - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Accuracy
        cv2.putText(
            frame,
            f"Accuracy: {confidence:.1f}%",
            (left, top - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # Gender
        cv2.putText(
            frame,
            f"Gender: {gender}",
            (left, bottom + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    cv2.imshow(
        "Face Recognition + Gender Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()