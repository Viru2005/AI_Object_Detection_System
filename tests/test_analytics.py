
from src.detector import ObjectDetector
from src.analytics import analyze_detections

detector = ObjectDetector()

_, detections = detector.detect_image(
    "data/images/test.jpg"
)

analytics = analyze_detections(detections)

print("\nOBJECT ANALYTICS")
print("----------------")

print("Total Objects:", analytics["total_objects"])

print("\nObject Counts:")

for name, count in analytics["object_counts"].items():
    print(f"{name}: {count}")

print(
    "\nAverage Confidence:",
    analytics["average_confidence"],
    "%"
)

print("\nDetection Details:")
print(analytics["table"])
