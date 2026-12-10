
from ultralytics import YOLO
from pathlib import Path
import cv2


class ObjectDetector:

    def __init__(self, model_path="models/yolo11n.pt"):
        self.model_path = model_path

        if Path(model_path).exists():
            self.model = YOLO(model_path)
        else:
            self.model = YOLO("yolo11n.pt")

    def detect_image(
        self,
        image_path,
        output_path="outputs/detected_image.jpg"
    ):
        image_path = str(image_path)
        output_path = str(output_path)

        results = self.model.predict(
            source=image_path,
            conf=0.25,
            save=False,
            verbose=False
        )

        annotated_image = results[0].plot()

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(output_path, annotated_image)

        detections = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            detections.append({
                "object": self.model.names[class_id],
                "confidence": round(confidence * 100, 2)
            })

        return annotated_image, detections
