
from collections import Counter
import pandas as pd


def analyze_detections(detections):

    if not detections:
        return {
            "total_objects": 0,
            "object_counts": {},
            "average_confidence": 0,
            "table": pd.DataFrame()
        }

    object_counts = Counter(
        item["object"] for item in detections
    )

    average_confidence = sum(
        item["confidence"] for item in detections
    ) / len(detections)

    df = pd.DataFrame(detections)

    return {
        "total_objects": len(detections),
        "object_counts": dict(object_counts),
        "average_confidence": round(average_confidence, 2),
        "table": df
    }
