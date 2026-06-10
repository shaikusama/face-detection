import face_recognition
import os
import pickle

known_encodings = []
known_names = []

base_dir = "data/registered_faces"

for person in os.listdir(base_dir):
    person_dir = os.path.join(base_dir, person)

    if not os.path.isdir(person_dir):
        continue

    for image_name in os.listdir(person_dir):
        image_path = os.path.join(person_dir, image_name)

        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(person)

data = {
    "encodings": known_encodings,
    "names": known_names
}

os.makedirs("models", exist_ok=True)

with open("models/face_model.pkl", "wb") as f:
    pickle.dump(data, f)

print("Training Completed Successfully!")