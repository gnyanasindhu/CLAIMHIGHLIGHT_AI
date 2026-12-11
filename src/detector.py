from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

def load_detector(weights_path):
    path = Path(weights_path)
    if not path.exists():
        return None, f"Model weights not found: {path}. Add your trained YOLO best.pt file."
    try:
        from ultralytics import YOLO
        return YOLO(str(path)), "Model loaded."
    except Exception as exc:
        return None, f"Could not load YOLO model: {exc}"

def run_detection(model, image, confidence=0.25):
    results = model.predict(source=np.array(image), conf=confidence, verbose=False)
    result = results[0]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    detections = []
    names = result.names
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            detections.append({
                "class_id": cls_id,
                "label": str(names.get(cls_id, cls_id)),
                "confidence": round(float(box.conf.item()), 4),
                "x1": round(float(box.xyxy[0][0].item()), 1),
                "y1": round(float(box.xyxy[0][1].item()), 1),
                "x2": round(float(box.xyxy[0][2].item()), 1),
                "y2": round(float(box.xyxy[0][3].item()), 1),
            })
    return {"annotated": annotated, "detections": detections}
