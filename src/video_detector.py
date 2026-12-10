
from ultralytics import YOLO
from pathlib import Path
import cv2


class VideoDetector:

    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect_video(
        self,
        video_path,
        output_path="outputs/detected_video.mp4"
    ):

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError("Unable to open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            fps = 25

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height)
        )

        total_frames = 0
        total_detections = 0
        object_counts = {}

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                results = self.model.predict(
                    frame,
                    conf=0.25,
                    verbose=False
                )

                result = results[0]
                annotated_frame = result.plot()

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    object_name = self.model.names[class_id]

                    object_counts[object_name] = (
                        object_counts.get(object_name, 0) + 1
                    )

                    total_detections += 1

                writer.write(annotated_frame)
                total_frames += 1

        finally:
            cap.release()
            writer.release()

        return {
            "total_frames": total_frames,
            "total_detections": total_detections,
            "object_counts": object_counts,
            "output_path": output_path
        }
