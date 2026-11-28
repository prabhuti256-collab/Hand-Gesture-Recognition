# ✋ Hand Gesture Recognition Using Machine Learning

## Project Overview

Hand Gesture Recognition is an AI-powered computer vision application that identifies hand gestures in real time using a webcam.

The system uses MediaPipe to detect 21 hand landmarks and extracts their X, Y and Z coordinates. These features are passed to a trained Random Forest Classifier to predict the corresponding hand gesture.

The application provides a user-friendly Streamlit dashboard for live gesture recognition and model performance visualization.

## Features

- Real-time hand gesture recognition using a webcam.
- Hand landmark detection using MediaPipe.
- Feature extraction using 21 hand landmarks.
- Random Forest classification model.
- Live gesture prediction with confidence percentage.
- Professional Streamlit dashboard.
- Model performance metrics and visualizations.
- Support for five different hand gestures.

## Supported Gestures

1. Fist
2. Open Palm
3. Pointing Up
4. Thumbs Up
5. Victory

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| MediaPipe | Hand landmark detection |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Gesture classification |
| Streamlit | Web application |
| Streamlit-WebRTC | Live webcam streaming |
| Joblib | Model loading |

## System Architecture

1. Webcam captures the user's hand.
2. OpenCV processes the video frames.
3. MediaPipe detects 21 hand landmarks.
4. X, Y and Z coordinates are extracted.
5. Landmark features are normalized.
6. The Random Forest model predicts the gesture.
7. The application displays the predicted gesture and confidence score.

## Dataset Information

- Total samples: 1,000
- Training samples: 800
- Testing samples: 200
- Number of gesture classes: 5
- Features per sample: 63

## Model Performance

The saved evaluation results are:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1 Score | 100% |

*These are the recorded evaluation results on the existing test split. Performance on newly collected samples may differ.*

## Project Structure

```text
Hand-Gesture-Recognition/
│
├── dataset/
├── app.py
├── collect_data.py
├── train_model.py
├── recognize_gesture.py
├── predict.py
├── gesture_model.pkl
├── model_metrics.json
├── confusion_matrix.png
├── gesture_distribution.png
├── classification_report.txt
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Hand-Gesture-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

Allow webcam access when prompted.

## Future Scope

- Support for multiple hand detection.
- Recognition of additional hand gestures.
- Sign language recognition.
- Integration with voice assistants.
- Gesture-controlled computer applications.
- Improved model generalization using larger datasets.

## Conclusion

This project demonstrates how computer vision and machine learning can be combined to build a real-time hand gesture recognition system. It uses MediaPipe for landmark extraction and Random Forest for gesture classification, with Streamlit providing an interactive interface.

## Author

AI/ML Final Year Project

**Project:** Hand Gesture Recognition Using Machine Learning

