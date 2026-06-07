import cv2
import threading
import time

class CameraController:
    """
    Manages concurrent RGB and thermal capture threads.
    Handles synchronization and frame buffering.
    If a second physical camera (Thermal) is connected, it uses it.
    Otherwise, it falls back to a simulated thermal feed for demo purposes.
    """
    def __init__(self, rgb_id=0, thermal_id=1):
        self.rgb_id = rgb_id
        self.thermal_id = thermal_id
        
        # 1. Open RGB Camera
        self.cap_rgb = cv2.VideoCapture(self.rgb_id)
        if not self.cap_rgb.isOpened():
            print(f"Error: Could not open RGB camera (ID: {self.rgb_id}).")
            self.running = False
            return
            
        # 2. Open Thermal Camera (Hardware)
        self.cap_thermal = cv2.VideoCapture(self.thermal_id)
        self.hardware_thermal_active = self.cap_thermal.isOpened()
        
        if self.hardware_thermal_active:
            print(f"SUCCESS: Physical Thermal Camera found at ID {self.thermal_id}!")
        else:
            print(f"WARNING: No physical thermal camera found at ID {self.thermal_id}. Using SIMULATED thermal feed.")
            
        self.running = True
        self.rgb_frame = None
        self.thermal_frame = None
        self.lock = threading.Lock()
        
        # Start the capture thread
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        while self.running:
            ret_rgb, frame_rgb = self.cap_rgb.read()
            
            if ret_rgb:
                with self.lock:
                    self.rgb_frame = frame_rgb.copy()
                    
                    if self.hardware_thermal_active:
                        # Read from the actual physical thermal sensor
                        ret_therm, frame_therm = self.cap_thermal.read()
                        if ret_therm:
                            self.thermal_frame = frame_therm.copy()
                    else:
                        # Fallback: Simulate Thermal frame by applying a colormap to the grayscale RGB
                        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_BGR2GRAY)
                        self.thermal_frame = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
            else:
                time.sleep(0.01)

    def get_frames(self):
        """Returns synchronized RGB and Thermal frames."""
        with self.lock:
            if self.rgb_frame is not None and self.thermal_frame is not None:
                return self.rgb_frame.copy(), self.thermal_frame.copy()
            return None, None

    def release(self):
        self.running = False
        self.thread.join()
        if self.cap_rgb.isOpened():
            self.cap_rgb.release()
        if self.hardware_thermal_active and self.cap_thermal.isOpened():
            self.cap_thermal.release()
