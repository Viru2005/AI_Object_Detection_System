
import streamlit as st
import sys
import json
import tempfile
from pathlib import Path
from datetime import datetime

import cv2
import pandas as pd
from PIL import Image


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from src.detector import ObjectDetector
from src.video_detector import VideoDetector
from src.analytics import analyze_detections


HISTORY_FILE = ROOT / "reports" / "detection_history.json"

HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# SAVE DETECTION HISTORY
# ==========================================

def save_detection_history(record):

    if HISTORY_FILE.exists():

        try:
            history = json.loads(
                HISTORY_FILE.read_text(encoding="utf-8")
            )

        except (json.JSONDecodeError, OSError):
            history = []

    else:
        history = []

    history.append(record)

    HISTORY_FILE.write_text(
        json.dumps(history, indent=4),
        encoding="utf-8"
    )


# ==========================================
# LOAD AI MODELS
# ==========================================

@st.cache_resource
def load_image_detector():

    return ObjectDetector()


@st.cache_resource
def load_video_detector():

    return VideoDetector()


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Object Detection System",
    page_icon="🎯",
    layout="wide"
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎯 AI Detection")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Detection",
        "Video Detection",
        "Webcam Capture",
        "Analytics",
        "Detection History"
    ]
)


st.sidebar.divider()

st.sidebar.caption(
    "AI Object Detection System"
)

st.sidebar.caption(
    "Python | YOLO11 | OpenCV | Streamlit"
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("🎯 AI Object Detection System")

    st.write(
        "An intelligent computer vision application "
        "powered by YOLO11."
    )

    st.subheader("Project Features")

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Model", "YOLO11")
    col2.metric("Image Detection", "Available")
    col3.metric("Video Detection", "Available")

    st.divider()

    st.subheader("Available Modules")

    st.markdown("""
    1. **Image Detection:** Upload images and identify objects.
    2. **Video Detection:** Detect objects across video frames.
    3. **Webcam Capture:** Capture and analyze webcam images.
    4. **Analytics:** View object counts and confidence scores.
    5. **Detection History:** Review previous detection sessions.
    """)

    st.info(
        "Select a module from the sidebar to get started."
    )


# ==========================================
# IMAGE DETECTION
# ==========================================

elif page == "Image Detection":

    st.title("🖼️ Image Object Detection")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

        if st.button("Detect Objects", type="primary"):

            try:

                with st.spinner("Detecting objects..."):

                    detector = load_image_detector()

                    with tempfile.TemporaryDirectory() as temp_dir:

                        input_path = Path(temp_dir) / "input.jpg"
                        output_path = Path(temp_dir) / "detected.jpg"

                        image.save(input_path)

                        annotated, detections = (
                            detector.detect_image(
                                input_path,
                                output_path
                            )
                        )

                        annotated_rgb = cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        )

                        analytics = analyze_detections(detections)

                        st.session_state["last_detections"] = detections

                        st.session_state["last_image_analytics"] = analytics

                        # Save detection history
                        save_detection_history({
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "type": "Image",
                            "filename": uploaded_file.name,
                            "total_objects": analytics["total_objects"],
                            "average_confidence": (
                                analytics["average_confidence"]
                            ),
                            "object_counts": (
                                analytics["object_counts"]
                            )
                        })

                        st.success("Image detection completed!")

                        st.subheader("Detection Result")

                        st.image(
                            annotated_rgb,
                            width="stretch"
                        )

                        st.download_button(
                            "Download Detected Image",
                            data=output_path.read_bytes(),
                            file_name="detected_image.jpg",
                            mime="image/jpeg"
                        )

                        st.divider()

                        st.subheader("Detection Summary")

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Total Objects",
                            analytics["total_objects"]
                        )

                        col2.metric(
                            "Average Confidence",
                            f'{analytics["average_confidence"]}%'
                        )

                        st.subheader("Detected Objects")

                        st.dataframe(
                            analytics["table"],
                            width="stretch",
                            hide_index=True
                        )

            except Exception as e:

                st.error(f"Image detection failed: {e}")


# ==========================================
# VIDEO DETECTION
# ==========================================

elif page == "Video Detection":

    st.title("🎬 Video Object Detection")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("Process Video", type="primary"):

            try:

                with st.spinner(
                    "Processing video. Please wait..."
                ):

                    detector = load_video_detector()

                    with tempfile.TemporaryDirectory() as temp_dir:

                        input_path = Path(temp_dir) / "input.mp4"

                        output_path = (
                            Path(temp_dir) / "detected_video.mp4"
                        )

                        input_path.write_bytes(
                            uploaded_video.getvalue()
                        )

                        results = detector.detect_video(
                            input_path,
                            output_path
                        )

                        # Save video history
                        save_detection_history({
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "type": "Video",
                            "filename": uploaded_video.name,
                            "total_objects": (
                                results["total_detections"]
                            ),
                            "average_confidence": None,
                            "object_counts": (
                                results["object_counts"]
                            )
                        })

                        st.success(
                            "Video processing completed!"
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Total Frames",
                            results["total_frames"]
                        )

                        col2.metric(
                            "Total Detections",
                            results["total_detections"]
                        )

                        st.subheader("Processed Video")

                        video_bytes = output_path.read_bytes()

                        st.video(video_bytes)

                        st.download_button(
                            "Download Processed Video",
                            data=video_bytes,
                            file_name="detected_video.mp4",
                            mime="video/mp4"
                        )

                        st.subheader("Object Count Distribution")

                        if results["object_counts"]:

                            count_df = pd.DataFrame(
                                list(
                                    results["object_counts"].items()
                                ),
                                columns=["Object", "Count"]
                            )

                            st.bar_chart(
                                count_df.set_index("Object")
                            )

                            st.dataframe(
                                count_df,
                                width="stretch",
                                hide_index=True
                            )

                        else:

                            st.info(
                                "No objects detected in this video."
                            )

            except Exception as e:

                st.error(f"Video detection failed: {e}")


# ==========================================
# WEBCAM CAPTURE
# ==========================================

elif page == "Webcam Capture":

    st.title("📷 Webcam Object Detection")

    st.write(
        "Capture an image using your webcam "
        "and detect objects with YOLO11."
    )

    camera_image = st.camera_input(
        "Take a picture"
    )

    if camera_image:

        image = Image.open(camera_image).convert("RGB")

        if st.button("Detect Webcam Objects", type="primary"):

            try:

                with st.spinner("Analyzing webcam image..."):

                    detector = load_image_detector()

                    with tempfile.TemporaryDirectory() as temp_dir:

                        input_path = Path(temp_dir) / "webcam.jpg"

                        output_path = (
                            Path(temp_dir) / "webcam_detected.jpg"
                        )

                        image.save(input_path)

                        annotated, detections = (
                            detector.detect_image(
                                input_path,
                                output_path
                            )
                        )

                        annotated_rgb = cv2.cvtColor(
                            annotated,
                            cv2.COLOR_BGR2RGB
                        )

                        analytics = analyze_detections(detections)

                        # Save webcam results
                        st.session_state["last_detections"] = detections

                        st.session_state["last_image_analytics"] = analytics

                        save_detection_history({
                            "timestamp": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "type": "Webcam",
                            "filename": "webcam_capture.jpg",
                            "total_objects": analytics["total_objects"],
                            "average_confidence": (
                                analytics["average_confidence"]
                            ),
                            "object_counts": (
                                analytics["object_counts"]
                            )
                        })

                        st.success(
                            "Webcam detection completed!"
                        )

                        st.subheader("Detection Result")

                        st.image(
                            annotated_rgb,
                            width="stretch"
                        )

                        st.download_button(
                            "Download Webcam Result",
                            data=output_path.read_bytes(),
                            file_name="webcam_detection.jpg",
                            mime="image/jpeg"
                        )

                        st.metric(
                            "Total Objects",
                            analytics["total_objects"]
                        )

                        st.dataframe(
                            analytics["table"],
                            width="stretch",
                            hide_index=True
                        )

            except Exception as e:

                st.error(f"Webcam detection failed: {e}")


# ==========================================
# ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    st.title("📊 Object Detection Analytics")

    detections = st.session_state.get(
        "last_detections",
        []
    )

    if detections:

        analytics = analyze_detections(detections)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Objects",
            analytics["total_objects"]
        )

        col2.metric(
            "Object Categories",
            len(analytics["object_counts"])
        )

        col3.metric(
            "Average Confidence",
            f'{analytics["average_confidence"]}%'
        )

        st.divider()

        st.subheader("Object Count Distribution")

        count_df = pd.DataFrame(
            list(analytics["object_counts"].items()),
            columns=["Object", "Count"]
        )

        st.bar_chart(
            count_df.set_index("Object")
        )

        st.subheader("Detection Details")

        st.dataframe(
            analytics["table"],
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Analytics CSV",
            data=analytics["table"].to_csv(index=False),
            file_name="detection_analytics.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No detection results available. "
            "Go to Image Detection or Webcam Capture, "
            "run detection, and return here."
        )


# ==========================================
# DETECTION HISTORY PAGE
# ==========================================

elif page == "Detection History":

    st.title("📁 Detection History")

    if HISTORY_FILE.exists():

        try:

            history = json.loads(
                HISTORY_FILE.read_text(encoding="utf-8")
            )

        except (json.JSONDecodeError, OSError):

            history = []

        if history:

            df = pd.DataFrame(history)

            st.metric(
                "Total Detection Sessions",
                len(df)
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Image Sessions",
                len(df[df["type"] == "Image"])
            )

            col2.metric(
                "Video Sessions",
                len(df[df["type"] == "Video"])
            )

            col3.metric(
                "Webcam Sessions",
                len(df[df["type"] == "Webcam"])
            )

            st.divider()

            st.subheader("Previous Detection Records")

            display_df = df.copy()

            display_df["object_counts"] = (
                display_df["object_counts"].apply(
                    lambda x: json.dumps(x)
                )
            )

            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Detection History CSV",
                data=display_df.to_csv(index=False),
                file_name="detection_history.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No detection history available yet."
            )

    else:

        st.info(
            "No detection history available yet. "
            "Run an image, video, or webcam detection first."
        )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Developed using Python, YOLO11, "
    "OpenCV and Streamlit."
)
