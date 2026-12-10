from pathlib import Path
from src.detector import ObjectDetector


def test_detector_initialization():
    detector = ObjectDetector()
    assert detector.model is not None


def test_sample_image_exists():
    image_path = Path("data/images/test.jpg")
    assert image_path.exists()