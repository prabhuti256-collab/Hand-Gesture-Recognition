
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import joblib
import json
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD MODEL AND METRICS
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("gesture_model.pkl")


@st.cache_data
def load_metrics():
    with open("model_metrics.json", "r") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f6fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338ca);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 36px;
    font-weight: bold;
}

.hero p {
    color: #dbeafe !important;
    font-size: 17px;
}

.section-title {
    color: #172554 !important;
    font-size: 24px;
    font-weight: bold;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dbe3f0;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"],
div[data-testid="stMetricDelta"] {
    color: #172554 !important;
}

.info-card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #dbe3f0;
    min-height: 115px;
}

.info-card h3 {
    color: #4338ca !important;
    font-size: 17px;
}

.info-card p {
    color: #334155 !important;
    font-size: 14px;
}

.stMarkdown p,
.stMarkdown li {
    color: #334155;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("✋ Gesture AI")

    st.success("Model Loaded Successfully")

    st.markdown("---")

    st.subheader("Project Information")

    st.write("**Model:** Random Forest")
    st.write("**Framework:** MediaPipe")
    st.write("**Computer Vision:** OpenCV")
    st.write("**Interface:** Streamlit")

    st.markdown("---")

    st.subheader("Detection Instructions")

    st.write("1. Start the webcam.")
    st.write("2. Allow camera permission.")
    st.write("3. Show one hand clearly.")
    st.write("4. Hold your gesture steady.")

    st.markdown("---")

    st.caption("AI/ML Final Year Project")

# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>✋ Hand Gesture Recognition</h1>
    <p>
        Intelligent real-time hand gesture detection
        powered by Artificial Intelligence and Computer Vision.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. SYSTEM OVERVIEW
# ==========================================

st.markdown(
    '<div class="section-title">System Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("AI Model", "Random Forest")

with c2:
    st.metric("Input Features", "63")

with c3:
    st.metric("Hand Landmarks", "21")

with c4:
    st.metric("Maximum Hands", "1")

st.markdown("---")

# ==========================================
# 7. GESTURE RECOGNITION PROCESSOR
# ==========================================

class GestureProcessor(VideoTransformerBase):

    def __init__(self):

        self.hands = mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

    def transform(self, frame):

        image = frame.to_ndarray(format="bgr24")

        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                landmarks = []

                for landmark in hand_landmarks.landmark:

                    landmarks.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                points = np.array(
                    landmarks
                ).reshape(21, 3)

                points = points - points[0]

                scale = np.max(np.abs(points))

                if scale > 0:
                    points = points / scale

                features = points.flatten().reshape(1, -1)

                prediction = model.predict(features)[0]

                probabilities = model.predict_proba(features)[0]

                confidence = float(
                    np.max(probabilities)
                ) * 100

                mp_draw.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                cv2.putText(
                    image,
                    f"Gesture: {prediction}",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    f"Confidence: {confidence:.1f}%",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        else:

            cv2.putText(
                image,
                "Show your hand to the camera",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

        return image

# ==========================================
# 8. LIVE GESTURE DETECTION
# ==========================================

st.markdown(
    '<div class="section-title">Live Gesture Detection</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.8, 1])

with left:

    webrtc_streamer(
        key="gesture-recognition",
        video_processor_factory=GestureProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

with right:

    st.markdown("### 🤖 AI Model Details")

    st.markdown("""
    <div class="info-card">
        <h3>Machine Learning</h3>
        <p>Random Forest Classifier</p>
    </div>
    <br>
    <div class="info-card">
        <h3>Feature Extraction</h3>
        <p>21 hand landmarks with X, Y and Z coordinates.</p>
    </div>
    <br>
    <div class="info-card">
        <h3>Prediction Engine</h3>
        <p>Real-time gesture classification with confidence scores.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# 9. MODEL PERFORMANCE DASHBOARD
# ==========================================

st.markdown(
    '<div class="section-title">📊 Model Performance Dashboard</div>',
    unsafe_allow_html=True
)

# Evaluation metrics

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

with m2:
    st.metric(
        "Precision",
        f"{metrics['Precision'] * 100:.2f}%"
    )

with m3:
    st.metric(
        "Recall",
        f"{metrics['Recall'] * 100:.2f}%"
    )

with m4:
    st.metric(
        "F1 Score",
        f"{metrics['F1 Score'] * 100:.2f}%"
    )

# Performance chart

st.subheader("Evaluation Metrics Comparison")

performance_data = {
    "Accuracy": metrics["Accuracy"],
    "Precision": metrics["Precision"],
    "Recall": metrics["Recall"],
    "F1 Score": metrics["F1 Score"]
}

st.bar_chart(performance_data)

# Dataset information

st.subheader("Dataset Information")

d1, d2, d3 = st.columns(3)

with d1:
    st.metric(
        "Total Samples",
        metrics["Total Samples"]
    )

with d2:
    st.metric(
        "Training Samples",
        metrics["Training Samples"]
    )

with d3:
    st.metric(
        "Testing Samples",
        metrics["Testing Samples"]
    )

# Gesture classes

st.subheader("Recognized Gesture Classes")

gesture_columns = st.columns(
    len(metrics["Classes"])
)

for i, gesture in enumerate(metrics["Classes"]):

    with gesture_columns[i]:

        st.info(
            gesture.replace("_", " ")
        )

st.caption(
    "Performance values are taken from the saved model evaluation results."
)

# ==========================================
# 10. HOW THE SYSTEM WORKS
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">⚙️ How the System Works</div>',
    unsafe_allow_html=True
)

step1, step2, step3 = st.columns(3)

with step1:

    st.markdown("""
    <div class="info-card">
        <h3>01. Capture</h3>
        <p>Webcam captures the user's hand in real time.</p>
    </div>
    """, unsafe_allow_html=True)

with step2:

    st.markdown("""
    <div class="info-card">
        <h3>02. Extract</h3>
        <p>MediaPipe detects 21 hand landmarks and extracts features.</p>
    </div>
    """, unsafe_allow_html=True)

with step3:

    st.markdown("""
    <div class="info-card">
        <h3>03. Predict</h3>
        <p>Random Forest identifies the gesture and calculates confidence.</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        Hand Gesture Recognition |
        AI/ML Final Year Project
    </div>
    """,
    unsafe_allow_html=True
)



