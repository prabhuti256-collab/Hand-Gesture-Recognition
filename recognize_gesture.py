
import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load trained model
model = joblib.load("gesture_model.pkl")
print("Model loaded successfully!")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
    hands.close()
    exit()

print("Hand Gesture Recognition Started!")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to capture video.")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture_text = "No Hand Detected"
    confidence_text = ""

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Extract 21 landmarks
            landmarks = []

            for landmark in hand_landmarks.landmark:
                landmarks.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            # Normalize landmarks
            landmarks = np.array(landmarks).reshape(21, 3)

            wrist = landmarks[0].copy()
            landmarks = landmarks - wrist

            max_value = np.max(np.abs(landmarks))

            if max_value > 0:
                landmarks = landmarks / max_value

            # Prepare 63 features
            features = landmarks.flatten().reshape(1, -1)

            # Predict gesture
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]

            confidence = np.max(probabilities) * 100

            gesture_text = f"Gesture: {prediction}"
            confidence_text = f"Confidence: {confidence:.2f}%"

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Display result
    cv2.putText(
        frame,
        gesture_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        confidence_text,
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.imshow("AI Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

print("Recognition stopped.")


