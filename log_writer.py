import csv
import os
import time

class LogWriter:
    """
    Writes detection events (timestamp, class, confidence, bounding box) 
    to an append-only local log file.
    """
    def __init__(self, log_file='detection_logs.csv'):
        self.log_file = log_file
        self._initialize_log()

    def _initialize_log(self):
        # Create the file with headers if it doesn't exist
        if not os.path.exists(self.log_file):
            with open(self.log_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Timestamp', 'Event Type', 'Class', 'Confidence', 'Bounding Box'])

    def log_event(self, event_type, cls, conf, bbox):
        """
        event_type: 'Visible Weapon' or 'Thermal Anomaly'
        cls: Name of the class or anomaly type
        conf: float confidence
        bbox: tuple (x, y, w, h)
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        bbox_str = f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"
        
        with open(self.log_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([timestamp, event_type, cls, f"{conf:.3f}", bbox_str])
