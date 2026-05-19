import cv2
import os
from deepface import DeepFace

# -----------------------------
# SETTINGS
# -----------------------------

KNOWN_FACES_DIR = "known_faces"

# Load known face image paths
known_face_paths = []

for file in os.listdir(KNOWN_FACES_DIR):

    if file.endswith(".jpg") or file.endswith(".png"):

        path = os.path.join(KNOWN_FACES_DIR, file)

        known_face_paths.append(path)

print("Known Faces Loaded:")
for path in known_face_paths:
    print(path)

# -----------------------------
# START WEBCAM
# -----------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    try:

        recognized_name = "Unknown"

        # Compare webcam frame with known faces
        for known_face in known_face_paths:

            result = DeepFace.verify(
                img1_path=frame,
                img2_path=known_face,
                enforce_detection=False,
                model_name="Facenet"
            )

            if result["verified"]:

                recognized_name = os.path.splitext(
                    os.path.basename(known_face)
                )[0]

                break

        # Display name
        cv2.putText(
            frame,
            recognized_name,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    except Exception as e:
        print("Error:", e)

    cv2.imshow("DeepFace Recognition System", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()