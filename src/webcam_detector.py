
from ultralytics import YOLO
import cv2


class WebcamDetector:

    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def start_detection(self, camera_index=0):

        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                "Cannot access webcam. Check camera connection."
            )

        print("Webcam started. Press Q to stop.")

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    print("Unable to read webcam frame.")
                    break

                results = self.model.predict(
                    frame,
                    conf=0.25,
                    verbose=False
                )

                annotated_frame = results[0].plot()

                cv2.imshow(
                    "YOLO11 Real-Time Object Detection",
                    annotated_frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
