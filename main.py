import cv2
import time
import logging

from camera_controller import CameraController
from fusion_engine import FusionEngine
from weapon_detector import WeaponDetector
from thermal_anomaly import ThermalAnomalyDetector
from alert_manager import AlertManager
from log_writer import LogWriter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MainController")

def main():
    logger.info("Initializing Sentinel AI Pipeline...")

    # 1. Initialize Modules
    camera = CameraController(rgb_id=0, thermal_id=1) # 0 for RGB, 1 for external Thermal USB
    fusion = FusionEngine(alpha=0.6)
    detector = WeaponDetector(model_path='yolov8n.pt', conf_threshold=0.5)
    thermal_analyzer = ThermalAnomalyDetector(camera="lepton_3_5", conf_threshold=0.55)
    alert = AlertManager(alert_duration=2.0)
    logger_writer = LogWriter()

    # Give camera time to warm up
    time.sleep(2.0)
    logger.info("Starting detection loop. Press 'q' to quit.")

    while True:
        # Step 1: Capture Frames
        rgb_frame, thermal_frame = camera.get_frames()
        if rgb_frame is None or thermal_frame is None:
            continue
            
        rgb_size = (rgb_frame.shape[1], rgb_frame.shape[0])

        # Step 2: Fuse Frames
        fused_frame = fusion.fuse_frames(rgb_frame, thermal_frame)

        # Step 3: Weapon Detection
        visible_detections, persons = detector.detect(fused_frame)
        
        # Step 4: Thermal Anomaly Check
        # Convert the simulated thermal to actual celsius array format for the analyzer
        # (For demo purposes we mock the array, but in a real scenario this comes from the Lepton SDK)
        thermal_celsius = cv2.cvtColor(thermal_frame, cv2.COLOR_BGR2GRAY).astype(float)
        # Normalize mock values to body temp range (33 - 37)
        thermal_celsius = 33.0 + (thermal_celsius / 255.0) * 5.0
        
        anomalies = thermal_analyzer.analyze_multiple(thermal_celsius, persons, rgb_size)

        # Step 5: Alerts and Logging
        for det in visible_detections:
            alert.trigger_alert()
            logger_writer.log_event("Visible Weapon", det['class'], det['conf'], det['bbox'])
            
        for anomaly in anomalies:
            if anomaly.detected:
                alert.trigger_alert()
                logger_writer.log_event("Thermal Anomaly", anomaly.anomaly_type.value, anomaly.confidence, anomaly.location)

        # Step 6: Render Outputs
        display_frame = alert.render_overlays(fused_frame, visible_detections, anomalies)

        cv2.imshow("Sentinel AI - Real-Time Detection", display_frame)

        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    logger.info("Shutting down...")
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
