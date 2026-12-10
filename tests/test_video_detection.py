
from src.video_detector import VideoDetector

detector = VideoDetector()

results = detector.detect_video(
    "data/videos/test_video.mp4"
)

print("\nVideo Detection Results")
print("-----------------------")

print("Total Frames:", results["total_frames"])
print("Total Detections:", results["total_detections"])

print("\nObject Counts:")

for name, count in results["object_counts"].items():
    print(f"{name}: {count}")

print("\nSaved Video:", results["output_path"])
