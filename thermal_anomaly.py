"""
thermal_anomaly.py
==================
Sentinel AI — Concealed Weapon Detection via Thermal Anomaly Analysis
University of Lahore  |  FYP BSCS-2021  |  Supervisor: Mr. Temur ul Hassan

PURPOSE:
    Detect weapons hidden under clothing by analysing surface temperature
    anomalies in the thermal camera feed. A metal weapon (gun/knife) pressed
    against the body creates a measurable cool or warm patch on the skin
    surface that shows as an anomaly in the thermal image.

SUPPORTED CAMERAS AND DETECTION RANGES:
    ┌─────────────────────────┬────────────┬────────┬──────────────────┐
    │ Camera                  │ Resolution │ FOV    │ Detection Range  │
    ├─────────────────────────┼────────────┼────────┼──────────────────┤
    │ FLIR Lepton 3.5         │  160×120   │  57°   │  2 – 5  metres  │
    │ FLIR Lepton 3.5 + lens  │  160×120   │  33°   │  4 – 8  metres  │
    │ FLIR Boson 320          │  320×256   │  50°   │  5 – 12 metres  │
    │ FLIR Tau 2 / Boson 640  │  640×512   │  45°   │ 10 – 25 metres  │
    │ FLIR A65 (research)     │  640×512   │  25°   │ 20 – 40 metres  │
    └─────────────────────────┴────────────┴────────┴──────────────────┘

PHYSICS OF DETECTION:
    Metal objects (steel, aluminium) have a thermal conductivity 10–100×
    higher than human tissue. When a gun or knife is pressed against the body,
    heat flows from the skin into the metal, leaving a cold patch typically
    1–4 °C cooler than the surrounding skin. This cold patch is detectable
    in the thermal image as a localised anomaly in the expected body-heat
    distribution.

    Factors that reduce detectability:
      • Thick insulating clothing (>15 mm fabric) attenuates the signal.
      • Large distance reduces spatial resolution.
      • High ambient temperature reduces body-metal contrast.
      • Recently fired weapons may appear WARM, not cold.

    This module handles both cold anomalies (inactive metal) and
    warm anomalies (recently discharged firearms).
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional, Tuple, List
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ThermalAnomaly")


# ──────────────────────────────────────────────────────────────────────────────
#  DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────

class AnomalyType(Enum):
    COLD = "cold"       # inactive metal weapon (most common)
    WARM = "warm"       # recently fired weapon (hot barrel)
    NONE = "none"


@dataclass
class WeaponAnomaly:
    detected:       bool
    anomaly_type:   AnomalyType
    confidence:     float           # 0.0 – 1.0
    location:       Tuple[int,int,int,int]  # (x, y, w, h) in thermal frame
    temperature_diff: float         # °C difference from body baseline
    estimated_range_m: float        # estimated person distance in metres
    in_range:       bool            # whether distance is within reliable range


# ──────────────────────────────────────────────────────────────────────────────
#  CAMERA PROFILES
# ──────────────────────────────────────────────────────────────────────────────

CAMERA_PROFILES = {
    "lepton_3_5": {
        "resolution":        (160, 120),
        "fov_h_deg":         57.0,
        "netd_mk":           50,        # thermal sensitivity in milli-Kelvin
        "min_range_m":       1.0,
        "max_range_m":       5.0,
        "description":       "FLIR Lepton 3.5 — standard FYP camera",
    },
    "lepton_tele": {
        "resolution":        (160, 120),
        "fov_h_deg":         33.0,      # narrow FOV lens added
        "netd_mk":           50,
        "min_range_m":       3.0,
        "max_range_m":       8.0,
        "description":       "FLIR Lepton 3.5 + telephoto lens",
    },
    "boson_320": {
        "resolution":        (320, 256),
        "fov_h_deg":         50.0,
        "netd_mk":           60,
        "min_range_m":       3.0,
        "max_range_m":       12.0,
        "description":       "FLIR Boson 320 — mid-range option",
    },
    "tau2_640": {
        "resolution":        (640, 512),
        "fov_h_deg":         45.0,
        "netd_mk":           30,
        "min_range_m":       5.0,
        "max_range_m":       25.0,
        "description":       "FLIR Tau 2 / Boson 640 — long-range option",
    },
}


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN DETECTOR CLASS
# ──────────────────────────────────────────────────────────────────────────────

class ThermalAnomalyDetector:
    """
    Analyses a thermal camera frame to detect concealed weapons on a person.

    Usage:
        detector = ThermalAnomalyDetector(camera="lepton_3_5")
        # thermal_celsius: 2D numpy array (H×W) with pixel values in °C
        # person_bbox_rgb: (x, y, w, h) from YOLOv8 person detection in RGB frame
        result = detector.analyze(thermal_celsius, person_bbox_rgb, rgb_frame_size)
        if result.detected:
            print(f"Concealed weapon suspected — confidence {result.confidence:.0%}")
    """

    # Human body surface temperature reference values (°C)
    BODY_TEMP_MIN    = 33.0   # coolest body surface (hands, feet)
    BODY_TEMP_MAX    = 37.5   # warmest core body surface
    BODY_TEMP_IDEAL  = 35.5   # typical torso surface in normal conditions

    # Anomaly thresholds
    COLD_DIFF        = 1.5    # °C cooler than baseline → cold anomaly
    WARM_DIFF        = 3.0    # °C warmer than baseline → warm (fired) anomaly
    MIN_ANOMALY_AREA = 0.03   # at least 3% of torso must be anomalous
    MAX_ANOMALY_AREA = 0.45   # body-wide anomaly is noise, not weapon
    MIN_PIXEL_COUNT  = 12     # need at least 12 pixels to make a decision

    # Person width used for range estimation (average shoulder width)
    PERSON_WIDTH_M   = 0.45

    def __init__(self, camera: str = "lepton_3_5", conf_threshold: float = 0.55):
        """
        Parameters
        ----------
        camera : str
            Camera profile key from CAMERA_PROFILES dict.
        conf_threshold : float
            Minimum confidence (0–1) to report an anomaly as detected.
        """
        if camera not in CAMERA_PROFILES:
            raise ValueError(f"Unknown camera '{camera}'. "
                             f"Choose from: {list(CAMERA_PROFILES.keys())}")

        prof                  = CAMERA_PROFILES[camera]
        self.resolution       = prof["resolution"]      # (W, H)
        self.fov_h_deg        = prof["fov_h_deg"]
        self.netd_mk          = prof["netd_mk"]
        self.min_range_m      = prof["min_range_m"]
        self.max_range_m      = prof["max_range_m"]
        self.conf_threshold   = conf_threshold
        self.camera_name      = camera

        logger.info(f"ThermalAnomalyDetector initialised — {prof['description']}")
        logger.info(f"Reliable detection range: {self.min_range_m}–{self.max_range_m} m")

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(
        self,
        thermal_celsius: np.ndarray,
        person_bbox_rgb: Tuple[int, int, int, int],
        rgb_frame_size:  Tuple[int, int],
    ) -> WeaponAnomaly:
        """
        Analyse a single person's thermal signature for concealed weapons.

        Parameters
        ----------
        thermal_celsius : np.ndarray  shape (H, W)
            Thermal frame with pixel values in degrees Celsius.
        person_bbox_rgb : (x, y, w, h)
            Bounding box of the person in the RGB frame (from YOLOv8).
        rgb_frame_size : (width, height)
            Pixel dimensions of the RGB frame, used to map bbox → thermal.

        Returns
        -------
        WeaponAnomaly dataclass with all detection details.
        """
        th_h, th_w = thermal_celsius.shape[:2]
        rgb_w, rgb_h = rgb_frame_size

        # 1. Map RGB bounding box to thermal frame coordinates
        th_bbox = self._map_bbox_to_thermal(
            person_bbox_rgb, rgb_w, rgb_h, th_w, th_h
        )
        if th_bbox is None:
            return self._no_detection(0.0, False)

        # 2. Estimate person distance from pixel size
        _, _, bbox_w, _ = th_bbox
        estimated_range = self._estimate_range(bbox_w)
        in_range = self.min_range_m <= estimated_range <= self.max_range_m

        if not in_range:
            logger.debug(
                f"Person at ~{estimated_range:.1f} m — "
                f"outside reliable range ({self.min_range_m}–{self.max_range_m} m)"
            )
            return self._no_detection(estimated_range, in_range=False)

        # 3. Extract torso region from thermal frame
        torso_crop, torso_abs = self._extract_torso(thermal_celsius, th_bbox)
        if torso_crop is None or torso_crop.size < self.MIN_PIXEL_COUNT:
            return self._no_detection(estimated_range, in_range)

        # 4. Compute body baseline temperature in this crop
        baseline = self._compute_baseline(torso_crop)
        if baseline is None:
            return self._no_detection(estimated_range, in_range)

        # 5. Detect cold anomaly (inactive metal weapon)
        cold_result = self._detect_cold_anomaly(torso_crop, baseline, torso_abs)

        # 6. Detect warm anomaly (recently discharged firearm)
        warm_result = self._detect_warm_anomaly(torso_crop, baseline, torso_abs)

        # 7. Choose the stronger signal
        if cold_result[0] >= warm_result[0]:
            confidence, anomaly_loc, temp_diff, atype = (*cold_result, AnomalyType.COLD)
        else:
            confidence, anomaly_loc, temp_diff, atype = (*warm_result, AnomalyType.WARM)

        detected = confidence >= self.conf_threshold

        return WeaponAnomaly(
            detected=detected,
            anomaly_type=atype if detected else AnomalyType.NONE,
            confidence=round(confidence, 3),
            location=anomaly_loc,
            temperature_diff=round(temp_diff, 2),
            estimated_range_m=round(estimated_range, 1),
            in_range=in_range,
        )

    def analyze_multiple(
        self,
        thermal_celsius: np.ndarray,
        person_bboxes: List[Tuple[int, int, int, int]],
        rgb_frame_size: Tuple[int, int],
    ) -> List[WeaponAnomaly]:
        """Analyse multiple persons in the same frame."""
        return [
            self.analyze(thermal_celsius, bbox, rgb_frame_size)
            for bbox in person_bboxes
        ]

    def get_range_info(self) -> dict:
        """Return camera range specifications for display / logging."""
        return {
            "camera":        self.camera_name,
            "min_range_m":   self.min_range_m,
            "max_range_m":   self.max_range_m,
            "resolution":    self.resolution,
            "fov_deg":       self.fov_h_deg,
            "sensitivity_mk":self.netd_mk,
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _map_bbox_to_thermal(self, bbox_rgb, rgb_w, rgb_h, th_w, th_h):
        """Scale RGB bounding box to thermal frame coordinates."""
        x, y, w, h = bbox_rgb
        scale_x = th_w / rgb_w
        scale_y = th_h / rgb_h
        tx = int(x * scale_x)
        ty = int(y * scale_y)
        tw = int(w * scale_x)
        th = int(h * scale_y)
        # Clip to frame bounds
        tx = max(0, min(tx, th_w - 1))
        ty = max(0, min(ty, th_h - 1))
        tw = max(1, min(tw, th_w - tx))
        th = max(1, min(th, th_h - ty))
        return (tx, ty, tw, th)

    def _estimate_range(self, person_pixel_width: int) -> float:
        """
        Estimate person distance using pinhole camera model.

        distance = (sensor_width_px × shoulder_width_m)
                   ÷ (2 × person_width_px × tan(fov_h/2))
        """
        if person_pixel_width <= 0:
            return float("inf")
        fov_half_rad = np.radians(self.fov_h_deg / 2.0)
        distance = (
            self.resolution[0] * self.PERSON_WIDTH_M
        ) / (
            2.0 * person_pixel_width * np.tan(fov_half_rad)
        )
        return max(0.1, distance)

    def _extract_torso(self, thermal, bbox):
        """
        Crop the torso region (skip head and legs) from the thermal frame.
        Returns (cropped_array, absolute_bbox) or (None, None).
        """
        x, y, w, h = bbox
        # Torso = middle 50% of height (skip top 25% head, bottom 25% legs)
        t_y1 = y + int(h * 0.25)
        t_y2 = y + int(h * 0.75)
        t_x1 = x + int(w * 0.10)
        t_x2 = x + int(w * 0.90)
        crop = thermal[t_y1:t_y2, t_x1:t_x2]
        if crop.size == 0:
            return None, None
        abs_bbox = (t_x1, t_y1, t_x2 - t_x1, t_y2 - t_y1)
        return crop, abs_bbox

    def _compute_baseline(self, torso: np.ndarray) -> Optional[float]:
        """
        Compute the baseline body temperature for this crop.
        Uses the median of pixels in the expected body-temperature range.
        """
        body_pixels = torso[
            (torso >= self.BODY_TEMP_MIN) & (torso <= self.BODY_TEMP_MAX)
        ]
        if body_pixels.size < self.MIN_PIXEL_COUNT:
            return None
        return float(np.median(body_pixels))

    def _detect_cold_anomaly(self, torso, baseline, abs_bbox):
        """
        Detect a cold patch (inactive metal weapon — most common case).
        Returns (confidence, location_bbox, temp_diff).
        """
        threshold = baseline - self.COLD_DIFF
        cold_mask = torso < threshold

        # Ignore pixels already below body temp range (background leakage)
        body_region = torso >= self.BODY_TEMP_MIN
        cold_mask = cold_mask & body_region

        anomaly_ratio = cold_mask.sum() / torso.size
        if not (self.MIN_ANOMALY_AREA <= anomaly_ratio <= self.MAX_ANOMALY_AREA):
            return 0.0, abs_bbox, 0.0

        # Temperature difference of the coldest anomalous patch
        anomalous_temps = torso[cold_mask]
        temp_diff = float(baseline - anomalous_temps.min())

        # Confidence: stronger signal and larger area → higher confidence
        area_score  = min(anomaly_ratio / 0.20, 1.0)
        diff_score  = min(temp_diff / (self.COLD_DIFF * 3), 1.0)
        confidence  = 0.5 * area_score + 0.5 * diff_score

        # Localise the anomaly region within the torso
        anomaly_loc = self._localise_anomaly(cold_mask, abs_bbox)

        return confidence, anomaly_loc, temp_diff

    def _detect_warm_anomaly(self, torso, baseline, abs_bbox):
        """
        Detect a warm patch (recently fired weapon — hot barrel/slide).
        Returns (confidence, location_bbox, temp_diff).
        """
        threshold = baseline + self.WARM_DIFF
        warm_mask = torso > threshold

        anomaly_ratio = warm_mask.sum() / torso.size
        if not (self.MIN_ANOMALY_AREA <= anomaly_ratio <= self.MAX_ANOMALY_AREA):
            return 0.0, abs_bbox, 0.0

        anomalous_temps = torso[warm_mask]
        temp_diff = float(anomalous_temps.max() - baseline)

        area_score = min(anomaly_ratio / 0.20, 1.0)
        diff_score = min(temp_diff / (self.WARM_DIFF * 2), 1.0)
        confidence = 0.4 * area_score + 0.6 * diff_score

        anomaly_loc = self._localise_anomaly(warm_mask, abs_bbox)
        return confidence, anomaly_loc, temp_diff

    def _localise_anomaly(self, mask, abs_bbox) -> Tuple[int,int,int,int]:
        """Find tightest bounding box around anomaly pixels."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any() or not cols.any():
            return abs_bbox
        r_min, r_max = np.where(rows)[0][[0, -1]]
        c_min, c_max = np.where(cols)[0][[0, -1]]
        ax = abs_bbox[0] + int(c_min)
        ay = abs_bbox[1] + int(r_min)
        aw = int(c_max - c_min) + 1
        ah = int(r_max - r_min) + 1
        return (ax, ay, aw, ah)

    def _no_detection(self, range_m, in_range) -> WeaponAnomaly:
        return WeaponAnomaly(
            detected=False, anomaly_type=AnomalyType.NONE,
            confidence=0.0, location=(0,0,0,0),
            temperature_diff=0.0,
            estimated_range_m=range_m,
            in_range=in_range,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  RANGE CALCULATOR UTILITY
# ──────────────────────────────────────────────────────────────────────────────

def calculate_detection_range(
    camera_profile:    str,
    target_width_m:    float = 0.45,  # shoulder width
    min_pixels_needed: int   = 12,
) -> dict:
    """
    Calculate the theoretical max detection range for a camera profile.

    Parameters
    ----------
    camera_profile : str      — key in CAMERA_PROFILES
    target_width_m : float    — width of the target in metres (default shoulder)
    min_pixels_needed : int   — minimum pixels across target for reliable detection

    Returns a dict with min/max range and coverage at key distances.
    """
    prof = CAMERA_PROFILES[camera_profile]
    res_w = prof["resolution"][0]
    fov_h = np.radians(prof["fov_h_deg"])

    # Max range: target fills exactly min_pixels_needed
    max_range = (res_w * target_width_m) / (2 * min_pixels_needed * np.tan(fov_h / 2))

    results = {
        "camera":            prof["description"],
        "resolution":        prof["resolution"],
        "fov_deg":           prof["fov_h_deg"],
        "max_range_m":       round(max_range, 1),
        "reliable_range_m":  prof["max_range_m"],
        "distances": {},
    }

    for d in [1, 2, 3, 5, 8, 10, 15, 20, 25, 30]:
        width_covered = 2 * d * np.tan(fov_h / 2)
        px_per_m      = res_w / width_covered
        px_on_person  = px_per_m * target_width_m
        results["distances"][f"{d}m"] = {
            "pixels_on_person": round(px_on_person, 1),
            "detectable":       px_on_person >= min_pixels_needed,
        }

    return results


# ──────────────────────────────────────────────────────────────────────────────
#  INTEGRATION EXAMPLE — plug into main.py
# ──────────────────────────────────────────────────────────────────────────────

def run_demo():
    """
    Demo showing how to integrate ThermalAnomalyDetector with main pipeline.
    Replace the synthetic frame with real camera output.
    """
    import time

    print("\n" + "="*60)
    print("  SENTINEL AI — Thermal Anomaly Detector Demo")
    print("="*60)

    # Show range table for all cameras
    print("\n📡 Detection Range Table (shoulder width = 0.45m, min 12px):\n")
    for key, prof in CAMERA_PROFILES.items():
        r = calculate_detection_range(key)
        print(f"  {prof['description']}")
        print(f"    Max range: {r['max_range_m']} m  |  Reliable: {prof['max_range_m']} m")
        detectable = [d for d, v in r["distances"].items() if v["detectable"]]
        not_det    = [d for d, v in r["distances"].items() if not v["detectable"]]
        print(f"    ✅ Detectable at: {', '.join(detectable)}")
        if not_det:
            print(f"    ❌ Not reliable: {', '.join(not_det)}")
        print()

    # ── Simulate a real detection scenario ───────────────────────────────────
    print("="*60)
    print("  Simulating detection at different ranges:")
    print("="*60)

    detector = ThermalAnomalyDetector(camera="lepton_3_5", conf_threshold=0.55)

    # Synthetic thermal frame (160×120), person in centre
    thermal_frame = np.full((120, 160), 35.5, dtype=np.float32)  # body temp

    # Simulate a person bounding box in RGB (1920×1080 frame)
    rgb_frame_size = (1920, 1080)

    # Test at 3 different scenarios
    scenarios = [
        {
            "name":         "Person at 3m — gun under thin shirt",
            "person_bbox":  (760, 200, 400, 680),   # large box → close range
            "weapon_temp":  33.0,                    # 2.5°C cooler than body
            "weapon_area":  (75, 55, 12, 8),         # in thermal coords
        },
        {
            "name":         "Person at 7m — knife under jacket (FLIR Lepton limit)",
            "person_bbox":  (840, 300, 240, 480),    # medium box
            "weapon_temp":  33.5,
            "weapon_area":  (75, 55, 8, 5),
        },
        {
            "name":         "Person at 12m — too far for FLIR Lepton 3.5",
            "person_bbox":  (880, 380, 160, 320),    # small box → far range
            "weapon_temp":  33.0,
            "weapon_area":  (77, 57, 5, 4),
        },
    ]

    for sc in scenarios:
        # Build synthetic thermal frame with weapon anomaly
        frame = np.full((120, 160), 35.5, dtype=np.float32)
        wx, wy, ww, wh = sc["weapon_area"]
        frame[wy:wy+wh, wx:wx+ww] = sc["weapon_temp"]

        result = detector.analyze(frame, sc["person_bbox"], rgb_frame_size)

        print(f"\n  Scenario: {sc['name']}")
        print(f"    Estimated range : {result.estimated_range_m} m")
        print(f"    In reliable range: {'✅ YES' if result.in_range else '❌ NO (upgrade camera)'}")
        print(f"    Detected        : {'⚠  YES' if result.detected else '○  No'}")
        print(f"    Confidence      : {result.confidence:.0%}")
        print(f"    Anomaly type    : {result.anomaly_type.value}")
        print(f"    Temp difference : {result.temperature_diff:.1f} °C")

    print("\n" + "="*60)
    print("  RECOMMENDATION FOR FYP:")
    print("  Phase 1 → FLIR Lepton 3.5 → set range = 2–5 m (honest)")
    print("  Phase 2 → FLIR Boson 320  → set range = 5–12 m")
    print("  Phase 2+ → FLIR Tau 2/A65 → set range = 10–25 m")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_demo()
