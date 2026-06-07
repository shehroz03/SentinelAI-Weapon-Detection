import cv2
import logging

logger = logging.getLogger("WeaponDetector")

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics package not found. pip install ultralytics to enable YOLOv8.")

class WeaponDetector:
    """
    Loads the YOLOv8 model, runs inference on the fused frame,
    applies Non-Maximum Suppression and returns bounding boxes with confidence scores.
    """
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.model = None
        if ULTRALYTICS_AVAILABLE:
            try:
                # Load the YOLOv8 model
                self.model = YOLO(model_path)
                logger.info(f"Loaded YOLO model: {model_path}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
        
        # Threat classes mapping. Since COCO doesn't explicitly have 'gun',
        # Phase 2 will use a custom model. For demo, we might use 'knife' (class 43 in COCO)
        self.threat_classes = [43] # 43 is knife in COCO
        
    def detect(self, frame):
        """
        Runs inference and returns a list of detections:
        [{'class': str, 'conf': float, 'bbox': (x, y, w, h)}]
        Also returns person bounding boxes for thermal anomaly check.
        """
        detections = []
        persons = []
        
        if self.model is None:
            return detections, persons

        # Run inference
        results = self.model(frame, verbose=False)[0]
        
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.conf_threshold:
                continue
                
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            
            # YOLO returns coordinates in xyxy format
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            
            if cls_id == 0:
                # It's a person
                persons.append((x1, y1, w, h))
                
            # For phase 1 prototype, if we see a knife or if user brings a custom model for gun
            if cls_id in self.threat_classes or cls_name == 'gun':
                detections.append({
                    'class': 'Weapon (' + cls_name + ')',
                    'conf': conf,
                    'bbox': (x1, y1, w, h)
                })
                
        return detections, persons
