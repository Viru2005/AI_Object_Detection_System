# AI Object Detection and Recognition System

An AI-powered object detection system built using Python, YOLO11, OpenCV, and Streamlit. It detects and recognizes objects in images, videos, and webcam captures, displaying bounding boxes, object labels, and confidence scores.

## Features

- **Image Detection:** Upload images and detect multiple objects.
- **Video Detection:** Process videos frame by frame.
- **Webcam Detection:** Capture webcam images and detect objects.
- **Object Recognition:** Identify objects using the YOLO11 model.
- **Bounding Boxes:** Display detected objects with labels and confidence scores.
- **Object Counting:** Count detected objects by category.
- **Analytics Dashboard:** Visualize detection statistics and confidence scores.
- **Detection History:** Save and review previous detection results.
- **CSV Export:** Download detection reports for further analysis.

## Technologies Used

- Python 3.11
- YOLO11 (Ultralytics)
- OpenCV
- PyTorch
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Plotly
- Pillow
- Pytest

## Project Structure

```text
AI_Object_Detection_System/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── images/
│   └── videos/
│
├── models/
├── outputs/
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── video_detector.py
│   ├── webcam_detector.py
│   └── analytics.py
│
├── tests/
│   ├── __init__.py
│   └── test_detector.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI_Object_Detection_System.git
cd AI_Object_Detection_System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

The YOLO model weights are downloaded automatically when required.

## Run the Application

Start the Streamlit dashboard:

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Run Automated Tests

```bash
python -m pytest tests/ -v
```

## Model Information

This project uses the YOLO11n model from Ultralytics for object detection.

The model supports object detection across multiple categories from the COCO dataset.

## Output

The system generates annotated images and videos containing:

- Object bounding boxes
- Object labels
- Confidence scores
- Detection statistics

Detection history is stored in:

```text
reports/detection_history.json
```

## Future Improvements

- Real-time webcam streaming inside the dashboard.
- Object tracking across video frames.
- Custom dataset training.
- Improved detection accuracy.
- Cloud deployment.
- Advanced detection analytics.

## Author

Developed as an AI and Machine Learning project.

## License

This project is intended for educational and research purposes.