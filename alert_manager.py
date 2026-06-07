import cv2
import time

class AlertManager:
    """
    Renders bounding-box overlays, activates the buzzer and manages alert duration and reset.
    """
    def __init__(self, alert_duration=2.0):
        self.alert_duration = alert_duration
        self.last_alert_time = 0.0
        
    def trigger_alert(self):
        """Activates the physical buzzer / alarm."""
        current_time = time.time()
        # Prevent rapid continuous beeping (throttle)
        if current_time - self.last_alert_time > 1.0:
            print("\a") # OS specific console beep
            print("[ALERT MANAGER] BUZZER ACTIVATED: Weapon Detected!")
            self.last_alert_time = current_time

    def is_alert_active(self):
        return (time.time() - self.last_alert_time) < self.alert_duration

    def render_overlays(self, frame, detections, thermal_anomalies):
        """
        Draws bounding boxes and labels for visible weapons and thermal anomalies.
        """
        if frame is None:
            return frame
            
        display_frame = frame.copy()
        alert_active = False

        # Draw Visible Weapon Detections (Red)
        for det in detections:
            x, y, w, h = det['bbox']
            conf = det['conf']
            cls = det['class']
            
            # Draw red bounding box
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
            
            # Draw label
            label = f"{cls} {conf:.2f}"
            cv2.putText(display_frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            alert_active = True

        # Draw Thermal Anomalies (Cyan for Cold, Orange for Warm)
        for anomaly in thermal_anomalies:
            if anomaly.detected:
                x, y, w, h = anomaly.location
                color = (255, 255, 0) if anomaly.anomaly_type.value == 'cold' else (0, 165, 255)
                
                # Draw dashed box (simulated via thickness/style in basic cv2)
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                
                label = f"Concealed? ({anomaly.temperature_diff:.1f}C) {anomaly.confidence:.2f}"
                cv2.putText(display_frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                alert_active = True

        # Global Alert Banner
        if alert_active or self.is_alert_active():
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 40), (0, 0, 255), -1)
            cv2.putText(display_frame, "THREAT DETECTED - ALERT ACTIVE", (20, 28), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

        return display_frame
