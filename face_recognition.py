import cv2
import numpy as np
import os
import geocoder


# --------------------------------
# KNN DISTANCE FUNCTION
# --------------------------------

def distance(v1, v2):
    return np.sqrt(((v1 - v2) ** 2).sum())


# --------------------------------
# KNN ALGORITHM
# --------------------------------

def knn(train, test, k=5):

    dist = []

    for i in range(train.shape[0]):

        ix = train[i, :-1]
        iy = train[i, -1]

        d = distance(test, ix)

        dist.append([d, iy])

    dk = sorted(
        dist, key=lambda x: x[0]
    )[:min(k, len(dist))]

    labels = np.array(dk)[:, -1]

    output = np.unique(
        labels, return_counts=True
    )

    index = np.argmax(output[1])

    return output[0][index]


# --------------------------------
# GET LOCATION
# --------------------------------

def get_location():

    try:
        print("Getting Location...")

        g = geocoder.ip('me')

        if g.ok:

            latitude = g.latlng[0] if g.latlng else None
            longitude = g.latlng[1] if g.latlng else None

            city = g.city or "Unknown"
            state = g.state or "Unknown"
            country = g.country or "Unknown"

            return latitude, longitude, city, state, country

    except Exception as e:
        print("Location Error:", e)

    return None, None, "Unavailable", "", ""


# --------------------------------
# LOAD FACE DATASET
# --------------------------------

dataset_path = "./data/"

face_data = []
labels = []

names = {}
class_id = 0

if not os.path.exists(dataset_path):
    raise FileNotFoundError("Data folder not found!")

for fx in sorted(os.listdir(dataset_path)):

    if fx.endswith(".npy"):

        data_item = np.load(
            os.path.join(dataset_path, fx)
        )

        if data_item.ndim != 2 or data_item.shape[1] != 30000:
            print("Skipping invalid dataset:", fx)
            continue

        names[class_id] = fx[:-4]

        print("Loaded:", fx)

        face_data.append(data_item)

        target = class_id * np.ones(
            (data_item.shape[0],)
        )

        labels.append(target)

        class_id += 1


if len(face_data) == 0:
    raise ValueError("No valid face dataset found!")


face_dataset = np.concatenate(
    face_data, axis=0
)

face_labels = np.concatenate(
    labels, axis=0
).reshape((-1, 1))

trainset = np.concatenate(
    (face_dataset, face_labels), axis=1
)

print("Dataset Shape:", face_dataset.shape)
print("Labels Shape:", face_labels.shape)
print("Training Set:", trainset.shape)


# --------------------------------
# INITIALIZE CAMERA
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera not found!")

face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_alt.xml"
)

if face_cascade.empty():
    cap.release()
    raise FileNotFoundError("Haarcascade XML file not found!")


# --------------------------------
# GET LIVE LOCATION
# --------------------------------

latitude, longitude, city, state, country = get_location()

print("City:", city)
print("State:", state)
print("Country:", country)
print("Latitude:", latitude)
print("Longitude:", longitude)


# --------------------------------
# FACE RECOGNITION
# --------------------------------

print("Face Recognition Started!")
print("Press 'q' to close the camera.")


try:

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        gray_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray_frame, 1.3, 5
        )

        # FACE DETECTION
        for face in faces:

            x, y, w, h = face

            offset = 10

            x1 = max(0, x - offset)
            y1 = max(0, y - offset)
            x2 = min(frame.shape[1], x + w + offset)
            y2 = min(frame.shape[0], y + h + offset)

            face_section = frame[y1:y2, x1:x2]

            face_section = cv2.resize(
                face_section, (100, 100)
            )

            # KNN PREDICTION
            out = knn(
                trainset,
                face_section.flatten()
            )

            pred_name = names[int(out)]

            # DISPLAY PERSON NAME
            cv2.putText(
                frame,
                pred_name,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2,
                cv2.LINE_AA
            )

            # DRAW RECTANGLE
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 255),
                2
            )

        # --------------------------------
        # DISPLAY LOCATION ON CAMERA
        # --------------------------------

        if latitude is not None and longitude is not None:

            cv2.putText(
                frame,
                f"Location: {city}, {state}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Country: {country}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Lat: {latitude:.6f}",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Long: {longitude:.6f}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        else:

            cv2.putText(
                frame,
                "Location Unavailable",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # SHOW CAMERA
        cv2.imshow(
            "Face Recognition + Live Location",
            frame
        )

        # EXIT USING Q
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break


except KeyboardInterrupt:

    print("\nProgram Interrupted!")


finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Camera Closed!")
    print("Face Recognition Stopped!")