import cv2
import numpy as np

class FusionEngine:
    """
    Aligns and resizes the thermal frame to the RGB resolution,
    normalises pixel values and merges them into a combined image.
    """
    def __init__(self, alpha=0.6):
        self.alpha = alpha

    def fuse_frames(self, rgb_frame, thermal_frame):
        """
        Fuses the RGB and Thermal frames into a single image.
        In a real deployment, a homography matrix is used for alignment.
        Here we assume they are pre-aligned (or simulated).
        """
        if rgb_frame is None or thermal_frame is None:
            return None
            
        # Ensure thermal frame is resized to match RGB frame
        if rgb_frame.shape[:2] != thermal_frame.shape[:2]:
            thermal_frame = cv2.resize(thermal_frame, (rgb_frame.shape[1], rgb_frame.shape[0]))
            
        # Visual Fusion: Blend the RGB and Thermal frames
        # This creates the "RGBT" visual representation.
        # rgb_weight = alpha, thermal_weight = 1 - alpha
        fused_frame = cv2.addWeighted(rgb_frame, self.alpha, thermal_frame, 1 - self.alpha, 0)
        
        return fused_frame
