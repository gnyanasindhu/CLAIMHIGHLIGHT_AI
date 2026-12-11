
from pathlib import Path
from ultralytics import YOLO


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Trained YOLO model
MODEL_PATH = BASE_DIR / "models" / "best.pt"


class VehicleDamageDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}"
            )

        self.model = YOLO(str(MODEL_PATH))
        self.class_names = self.model.names

    def detect(self, image_path, confidence=0.25):
        results = self.model.predict(
            source=str(image_path),
            conf=confidence,
            device="cpu",
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                score = float(box.conf[0])
                coordinates = box.xyxy[0].tolist()

                detections.append({
                    "damage": self.class_names[class_id],
                    "confidence": round(score, 4),
                    "box": [round(value, 2) for value in coordinates]
                })

        return detections
