from src.detector import ObjectDetector

detector = ObjectDetector()

image, detections = detector.detect_image(
    "data/images/test.jpg"
)

print("\nDetected Objects:")

for item in detections:
    print(f"{item['object']} - {item['confidence']}%")

print("\nSaved result: outputs/detected_image.jpg")