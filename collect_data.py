
import cv2
import mediapipe as mp
import pandas as pd
import os
import time

# ---------------- CONFIGURATION ----------------

DATASET_PATH = "dataset/gesture_data.csv"

GESTURES = {
    "1": "Open_Palm",
    "2": "Fist",
    "3": "Thumbs_Up",
    "4": "Victory",
    "5": "Pointing_Up"
}

SAMPLES_PER_GESTURE = 200
FRAME_INTERVAL = 5

# ---------------- MEDIAPIPE SETUP ----------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------- CREATE DATASET ----------------

os.makedirs("dataset", exist_ok=True)

columns = ["gesture"]

for i in range(21):
    columns.extend([f"x{i}", f"y{i}", f"z{i}"])

if os.path.exists(DATASET_PATH):
    dataset = pd.read_csv(DATASET_PATH)
else:
    dataset = pd.DataFrame(columns=columns)

print("Existing samples:", len(dataset))

# ---------------- LANDMARK PROCESSING ----------------

def extract_landmarks(hand_landmarks):

    points = []

    for landmark in hand_landmarks.landmark:
        points.append([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    # Normalize coordinates relative to wrist
    wrist = points[0]

    normalized = []

    for point in points:
        normalized.extend([
            point[0] - wrist[0],
            point[1] - wrist[1],
            point[2] - wrist[2]
        ])

    # Scale normalization
    scale = max(abs(value) for value in normalized)

    if scale > 0:
        normalized = [value / scale for value in normalized]

    return normalized

# ---------------- WEBCAM ----------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Could not open webcam. Check camera permissions."
    )

current_gesture = None
sample_count = 0
frame_count = 0

print("\nHAND GESTURE DATA COLLECTION")
print("----------------------------")

for key, gesture in GESTURES.items():
    print(f"Press {key} for {gesture}")

print("Press Q to quit.")

# ---------------- MAIN LOOP ----------------

try:
    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        # Select gesture using keyboard
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if chr(key) in GESTURES if key != 255 else False:
            selected = GESTURES[chr(key)]

            if selected != current_gesture:
                current_gesture = selected
                sample_count = 0
                print("\nCollecting:", current_gesture)

        # Detect hand
        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                if current_gesture is not None:

                    frame_count += 1

                    if (
                        frame_count % FRAME_INTERVAL == 0
                        and sample_count < SAMPLES_PER_GESTURE
                    ):

                        features = extract_landmarks(
                            hand_landmarks
                        )

                        row = [current_gesture] + features

                        dataset.loc[len(dataset)] = row

                        sample_count += 1

                        print(
                            f"{current_gesture}: "
                            f"{sample_count}/{SAMPLES_PER_GESTURE}"
                        )

        # Display instructions
        cv2.putText(
            frame,
            "Press 1-5 to select gesture | Q to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        if current_gesture:
            status = (
                f"{current_gesture}: "
                f"{sample_count}/{SAMPLES_PER_GESTURE}"
            )
        else:
            status = "Select a gesture to start"

        cv2.putText(
            frame,
            status,
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Hand Gesture Data Collection",
            frame
        )

        # Save samples after each frame
        if sample_count == SAMPLES_PER_GESTURE:
            dataset.to_csv(DATASET_PATH, index=False)
            current_gesture = None
            sample_count = 0
            print("\nGesture samples saved successfully!")

finally:
    dataset.to_csv(DATASET_PATH, index=False)

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("\nDataset saved at:", DATASET_PATH)
    print("Total samples:", len(dataset))


