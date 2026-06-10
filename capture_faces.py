import cv2
import os

name = input("Enter name: ")

folder = f"data/registered_faces/{name}"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while count < 50:
    ret, frame = cap.read()

    cv2.imshow("Capture Faces", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        cv2.imwrite(f"{folder}/{count}.jpg", frame)
        print(f"Saved image {count}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()