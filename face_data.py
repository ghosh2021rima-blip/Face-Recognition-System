import cv2
import numpy as np
import os

# Initialize Camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera not found!")

# Face Detection
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_alt.xml"
)

if face_cascade.empty():
    cap.release()
    raise FileNotFoundError("Haarcascade XML file not found!")

# Dataset Folder
dataset_path = "./data/"

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Person Name
file_name = input("Enter the name of the person: ").strip()

if not file_name:
    print("Name cannot be empty!")
    cap.release()
    raise SystemExit

face_data = []
skip = 0

print("Press 'q' to stop collecting face data.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame not received!")
            break

        gray_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray_frame, 1.3, 5
        )

        # Select Largest Face
        if len(faces) > 0:

            faces = sorted(
                faces,
                key=lambda f: f[2] * f[3]
            )

            x, y, w, h = faces[-1]

            offset = 10

            x1 = max(0, x - offset)
            y1 = max(0, y - offset)
            x2 = min(frame.shape[1], x + w + offset)
            y2 = min(frame.shape[0], y + h + offset)

            face_section = frame[y1:y2, x1:x2]

            face_section = cv2.resize(
                face_section, (100, 100)
            )

            skip += 1

            if skip % 10 == 0:
                face_data.append(face_section.flatten())
                print("Collected:", len(face_data))

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 255),
                2
            )

            cv2.imshow("Face Section", face_section)

        cv2.imshow("Face Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

except KeyboardInterrupt:
    print("\nCollection interrupted!")

finally:

    # Save Collected Data
    if len(face_data) > 0:

        face_data = np.asarray(face_data)

        save_path = os.path.join(
            dataset_path, file_name + ".npy"
        )

        np.save(save_path, face_data)

        print("Data Successfully Saved!")
        print("Total Faces:", len(face_data))
        print("Saved at:", save_path)

    else:
        print("No face data collected!")

    cap.release()
    cv2.destroyAllWindows()

    print("Camera Closed!")