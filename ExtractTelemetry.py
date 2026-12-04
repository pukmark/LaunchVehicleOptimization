"""Extract Starlink broadcast telemetry with resolution-aware crops and OCR."""

import argparse
from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytesseract


# ========== USER SETTINGS ==========
# VIDEO_URL = "https://x.com/i/broadcasts/1zqKVdlVyaYJB"  # X (Twitter) stream
# VIDEO_URL = "https://x.com/i/broadcasts/1vAxRDjaXwyGl"  # X (Twitter) stream SPHEREx
# VIDEO_URL = "https://x.com/i/broadcasts/1RKjpbVdykQJw"  # X (Twitter) O3b mPOWER
# VIDEO_URL = "https://x.com/i/broadcasts/1AxRnawMpzVxl"  # X (Twitter) CRS-34
# VIDEO_URL = "https://twitter.com/i/broadcasts/1zqKVdlVyaYJB"  # X (Twitter) COSMO-SkyMed FM3
# VIDEO_URL = "https://www.youtube.com/watch?v=6tyr0ld2ZB4&t=3231s"  # YouTube Sentinel-6B

# VIDEO_URL = "https://x.com/i/broadcasts/1yKAPwdemygxb"  # X (Twitter) Starlink 424
OUTPUT_DIR = Path("falcon9_telemetry")
VIDEO_FILENAME = OUTPUT_DIR / "falcon9_Starlink_LEO.mp4"

# How many frames per second to sample (effective)
SAMPLE_FPS = 1.0  # samples per second
# Optional zero-based frame index to bypass the interactive zero-time picker.
# None shows frames from START_TIME_SEC - 0.5 until you select 00:00:00.
FIRST_FRAME = None

# Optional: download and process from this broadcast timestamp (seconds).
# Set to None to process from the beginning.
START_TIME_SEC = 10*60+2  # skip the prelaunch portion of this broadcast
# Optional: download and process through this broadcast timestamp (seconds).
# Set to None to process through the end.
END_TIME_SEC = START_TIME_SEC + 8*60+46
START_SEP_SEC = START_TIME_SEC + 2*60+31  # video time ending stage 1; stage 2/booster start here
# Original video time when the broadcast switches to stage two after landing.
# Set this per broadcast, or pass --landing / --phase3-start. None disables it.
START_PHASE3_SEC = START_TIME_SEC + 8*60+32 #

# EXP: expendable; ASDS: drone ship; RTLS: return to launch site.
# EXP broadcasts have no booster telemetry after separation.
RECOVERY_MODE = "ASDS"
RECOVERY_MODES = ("EXP", "ASDS", "RTLS")

# Coordinates measured on a 3840x2160 frame, scaled to the input resolution.
# A different broadcast layout still needs manual tuning.
ROI_REFERENCE_SIZE = (3840, 2160)  # width, height
# Coordinates: [y1:y2, x1:x2]
# Start with something like lower-left box; adjust after preview (see function show_sample_frame)
# TELEMETRY_ROI_PHASE1 = {
#     # Bottom-left widget: SPEED only (km/h).
#     "speed": {"yx1": (644*3, 74*3), "yx2": (671*3, 150*3)},   # (y1, x1), (y2, x2) -- tune via show_sample_frame
#     # Dedicated altitude widget (km).
#     "altitude": {"yx1": (644*3, 172*3), "yx2": (671*3, 254*3)},  # tune visually
#     # Bottom-right widget: ACCELERATION only (g).
#     "acceleration": {"yx1": (647*3, 1029*3), "yx2": (671*3, 1105*3)},  # tune visually
#     # Bottom-center timer: T-/T+ hh:mm:ss. Sized to avoid the subtitle line below.
#     "time":  {"yx1": (654*3, 591*3), "yx2": (686*3, 733*3)},  # tune visually
# }

TELEMETRY_ROI_PHASE1 = {
    # Bottom-left widget: SPEED only (km/h).
    "speed": {"yx1": (647*3, 62*3), "yx2": (671*3, 140*3)},   # (y1, x1), (y2, x2) -- tune via show_sample_frame
    # Dedicated altitude widget (km).
    "altitude": {"yx1": (647*3, 172*3), "yx2": (671*3, 254*3)},  # tune visually
    # Bottom-right widget: ACCELERATION only (g).
    "acceleration": {"yx1": (647*3, 1029*3), "yx2": (671*3, 1105*3)},  # tune visually
    # Bottom-center timer: T-/T+ hh:mm:ss. Sized to avoid the subtitle line below.
    "time":  {"yx1": (646*3, 580*3), "yx2": (672*3, 725*3)},  # tune visually
}

# Phase 2 ROIs (after START_SEP_SEC). Tune these visually.
TELEMETRY_ROI_PHASE2 = {
    "speed": {"yx1": (647*3, 62*3), "yx2": (671*3, 140*3)},   # speed widget unchanged
    "altitude": {"yx1": (647*3, 172*3), "yx2": (671*3, 254*3)},  # booster return altitude (if present)
    "velocity2": {"yx1": (647*3, 1029*3), "yx2": (671*3, 1105*3)},  # acceleration widget now shows stage 2 velocity
    "altitude2": {"yx1": (647*3, 1138*3), "yx2": (671*3, 1215*3)},    # stage 2 altitude widget
    "time":  {"yx1": (646*3, 580*3), "yx2": (672*3, 725*3)},       # time widget unchanged
}

# TELEMETRY_ROI_PHASE2 = {
#     "speed": {"yx1": (644*3, 74*3), "yx2": (671*3, 150*3)},   # speed widget unchanged
#     "altitude": {"yx1": (644*3, 172*3), "yx2": (671*3, 254*3)},  # booster return altitude (if present)
#     "velocity2": {"yx1": (644*3, 1018*3), "yx2": (670*3, 1100*3)},  # acceleration widget now shows stage 2 velocity
#     "altitude2": {"yx1": (644*3, 1138*3), "yx2": (670*3, 1200*3)},    # stage 2 altitude widget
#     "time":  {"yx1": (654*3, 591*3), "yx2": (686*3, 733*3)},       # time widget unchanged
# }

# Phase 3: stage two continues after booster landing. Default crops use the
# left-side speed/altitude widgets; tune them for this broadcast with --preview.
TELEMETRY_ROI_PHASE3 = {
    "velocity2": {"yx1": (648*3, 401*3), "yx2": (672*3, 480*3)},
    "altitude2": {"yx1": (648*3, 809*3), "yx2": (672*3, 865*3)},
    "time":  {"yx1": (646*3, 580*3), "yx2": (672*3, 725*3)},
}

# ROI preview styling
ROI_BORDER_COLOR = (0, 255, 0)   # BGR
ROI_BORDER_THICKNESS = 2
ROI_LABEL_COLOR = (0, 255, 0)    # BGR
PREVIEW_MAX_WIDTH = 1280
PREVIEW_MAX_HEIGHT = 800

# Basic validity ranges for parsed telemetry (used to filter out OCR noise).
VEL_KMH_MIN, VEL_KMH_MAX = 0, 30000   # 0 to ~8.3 km/s
ALT_KM_MIN, ALT_KM_MAX = 0, 36000       # 0 to ~36,000 km
ACC_G_MIN, ACC_G_MAX = -20, 20          # reasonable g-range

# Continuity limits use video timestamps, so they also work at other sample rates.
STANDARD_GRAVITY_MPS2 = 9.80665
MAX_ACCELERATION_G = 10.0  # strict upper bound on speed/vertical acceleration
MAX_ACCEL_CHANGE_G_PER_SEC = 10.0  # acceleration gauge slew limit (g/s)
ALTITUDE_RESOLUTION_KM = 1.0  # allow for rounding of the broadcast altitude gauge
TIME_TOLERANCE_SEC = 1.0  # the broadcast timer only displays whole seconds

# Restrict OCR to digits and some punctuation to improve accuracy
# General config for telemetry gauges (speed/altitude).
TESSERACT_CONFIG = r"--psm 7 -c tessedit_char_whitelist=0123456789,+-.km/hKM/gG"
OCR_TIMEOUT_SEC = 10
PADDLE_OCR_MODEL = "en_PP-OCRv5_mobile_rec"
PADDLE_OCR_MIN_CONFIDENCE = 0.8
PADDLE_OCR_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "paddleocr"
# Dedicated config for the center timer (cleaner whitelist: digits, colon, T, +, -).
TIME_TESSERACT_CONFIG = r"--psm 7 -c tessedit_char_whitelist=0123456789:Tt:+-"

# If True, display each sampled frame with ROI overlays and cropped ROIs for debugging.
DEBUG_SHOW_SAMPLES = True
DEBUG_SHOW_DELAY_MS = 1  # delay passed to cv2.waitKey when showing debug windows

# ========== UTILITIES ==========

def run_cmd(cmd_list):
    print(">>", " ".join(cmd_list))
    subprocess.run(cmd_list, check=True)


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def video_clip_info(video_path):
    """Read the original broadcast interval of a downloaded clip, if present."""
    metadata_path = Path(video_path).with_suffix(Path(video_path).suffix + ".clip.json")
    if not metadata_path.exists():
        return None  # Existing local/full videos retain their original clock.
    try:
        info = json.loads(metadata_path.read_text())
        start, end = info['start'], info['end']
        if (not np.isfinite(start) or start < 0
                or end is not None and (not np.isfinite(end) or end <= start)):
            raise ValueError
        return info
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid video clip metadata: {metadata_path}") from exc


def download_video(start_time_sec=START_TIME_SEC, end_time_sec=END_TIME_SEC):
    """Save only the requested broadcast interval and return its time offset.

    A sidecar records the clip's original clock for cached downloads and later
    extraction. Existing videos without that sidecar are treated as full videos.
    """
    start = 0. if start_time_sec is None else float(start_time_sec)
    end = None if end_time_sec is None else float(end_time_sec)
    if not np.isfinite(start) or start < 0:
        raise ValueError("Download start time must be finite and nonnegative.")
    if end is not None and (not np.isfinite(end) or end <= start):
        raise ValueError("Download end time must be finite and greater than start time.")
    video_path = Path(VIDEO_FILENAME)
    if video_path.exists():
        info = video_clip_info(video_path)
        if info is not None:
            if (info.get('url') != VIDEO_URL or start < info['start']
                    or info['end'] is not None and (end is None or end > info['end'])):
                raise ValueError(f"{video_path} contains a different broadcast or time range. "
                                 "Choose another VIDEO_FILENAME for the requested clip.")
        print(f"[INFO] Video already exists: {video_path}")
        return float(info['start']) if info else 0.

    video_path.parent.mkdir(parents=True, exist_ok=True)
    # Use best mp4 format
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/mp4",
        "--merge-output-format", "mp4",
        "-o", str(video_path),
    ]
    if start > 0 or end is not None:
        stop = "inf" if end is None else f"{end:g}"
        cmd += ["--download-sections", f"*{start:g}-{stop}", "--force-keyframes-at-cuts"]
    cmd.append(VIDEO_URL)
    run_cmd(cmd)
    if not video_path.exists():
        raise RuntimeError(f"Downloader did not create the requested video: {video_path}")
    metadata_path = video_path.with_suffix(video_path.suffix + ".clip.json")
    metadata_path.write_text(json.dumps({'url': VIDEO_URL, 'start': start, 'end': end}, indent=2))
    print(f"[INFO] Downloaded broadcast {start:g}–{end if end is not None else 'end'} s to {video_path}")
    return start


def scaled_rois(frame_shape, rois):
    """Scale reference crops, rejecting empty or out-of-frame rectangles."""
    height, width = frame_shape[:2]
    ref_width, ref_height = ROI_REFERENCE_SIZE
    if min(height, width, ref_width, ref_height) <= 0:
        raise ValueError("Frame and ROI reference dimensions must be positive.")
    scaled = {}
    for name, roi in rois.items():
        y1, x1 = roi["yx1"]
        y2, x2 = roi["yx2"]
        if not (0 <= x1 < x2 <= ref_width and 0 <= y1 < y2 <= ref_height):
            raise ValueError(f"ROI {name!r} is outside the reference frame: {roi}")
        x1, x2 = round(x1 * width / ref_width), round(x2 * width / ref_width)
        y1, y2 = round(y1 * height / ref_height), round(y2 * height / ref_height)
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"ROI {name!r} is empty at {width}x{height} resolution.")
        scaled[name] = {"yx1": (y1, x1), "yx2": (y2, x2)}
    return scaled


def normalize_recovery_mode(recovery_mode):
    recovery_mode = RECOVERY_MODE if recovery_mode is None else recovery_mode
    if not isinstance(recovery_mode, str) or recovery_mode.strip().upper() not in RECOVERY_MODES:
        raise ValueError(f"Unknown recovery mode: {recovery_mode!r}; use EXP, ASDS, or RTLS.")
    return recovery_mode.strip().upper()


def validate_phase_times(separation_sec, landing_sec):
    for label, value in (("Separation", separation_sec), ("Phase 3 start", landing_sec)):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"{label} time must be finite and nonnegative.")
    if landing_sec is not None and separation_sec is not None and landing_sec < separation_sec:
        raise ValueError("Phase 3 start time cannot precede stage separation.")


def rois_at_time(frame_shape, time_sec, separation_sec, recovery_mode=None, *, landing_sec=START_PHASE3_SEC):
    """Select ascent, concurrent upper-stage/return, or post-landing gauges."""
    recovery_mode = normalize_recovery_mode(recovery_mode)
    if landing_sec is not None and time_sec >= landing_sec:
        rois = TELEMETRY_ROI_PHASE3
    elif separation_sec is not None and time_sec >= separation_sec:
        rois = TELEMETRY_ROI_PHASE2
    else:
        rois = TELEMETRY_ROI_PHASE1
    if rois is TELEMETRY_ROI_PHASE2 and recovery_mode == "EXP":
        rois = {name: roi for name, roi in rois.items() if name not in ("speed", "altitude")}
    return scaled_rois(frame_shape, rois)


def show_sample_frame(start_time_sec=None, *, video_path=None, separation_sec=START_SEP_SEC,
                      recovery_mode=None, video_time_offset=0., landing_sec=START_PHASE3_SEC):
    """Preview scaled crop rectangles for the selected video time."""
    validate_phase_times(separation_sec, landing_sec)
    video_path = VIDEO_FILENAME if video_path is None else Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        if start_time_sec is not None:
            if not np.isfinite(start_time_sec) or start_time_sec < 0:
                raise ValueError("Preview start time must be finite and nonnegative.")
            cap.set(cv2.CAP_PROP_POS_MSEC, start_time_sec * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read a frame at the requested preview time.")
    finally:
        cap.release()

    h, w = frame.shape[:2]
    print(f"[INFO] Frame resolution: {w}x{h}")
    rois = rois_at_time(frame.shape, (start_time_sec or 0) + video_time_offset,
                       separation_sec, recovery_mode, landing_sec=landing_sec)
    for name, roi in rois.items():
        y1, x1 = roi["yx1"]
        y2, x2 = roi["yx2"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), ROI_BORDER_COLOR, ROI_BORDER_THICKNESS)
        cv2.putText(frame, name, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ROI_LABEL_COLOR, 2)
    scale = min(PREVIEW_MAX_WIDTH / w, PREVIEW_MAX_HEIGHT / h, 1.0)
    if scale < 1:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    try:
        cv2.imshow("Sample frame with ROIs", frame)
        print("[INFO] Press any key in the image window to close.")
        cv2.waitKey(0)
    finally:
        cv2.destroyAllWindows()


def choose_zero_frame(video_path, start_time_sec, *, video_time_offset=0.):
    """Step forward from half a second before the start and select time zero.

    Times are local to the video. Return its exact zero-based frame index, or
    None when cancelled. A previously trimmed clip starts at its first frame
    if it does not contain the requested half-second lead-in.
    """
    cap = cv2.VideoCapture(str(video_path))
    window = "Choose 00:00:00 frame"
    window_open = False
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video reports an invalid FPS: {fps}")
        frame_idx = int(np.ceil(max(0., start_time_sec - 0.5) * fps))
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
            raise RuntimeError("Could not seek to the first frame for time-zero selection.")
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        window_open = True
        print("[INFO] Choose time zero: N/Space = next frame; Enter = select; Q/Esc = cancel.")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Reached the end of the video before a time-zero frame was selected.")
            height, width = frame.shape[:2]
            scale = min(PREVIEW_MAX_WIDTH / width, PREVIEW_MAX_HEIGHT / height, 1.)
            if scale < 1:
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                   interpolation=cv2.INTER_AREA)
            label = f"Frame {frame_idx} | broadcast {frame_idx / fps + video_time_offset:.3f}s"
            cv2.putText(frame, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2)
            cv2.putText(frame, "N/Space: next | Enter: set 00:00:00 | Q/Esc: cancel",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(window, frame)
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key in (13, 10):
                    print(f"[INFO] Selected frame {frame_idx} as 00:00:00.")
                    return frame_idx
                if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return None
                if key in (ord('n'), ord('N'), ord(' ')):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if window_open:
            cv2.destroyWindow(window)


def preprocess_roi(roi_img, invert=False, use_otsu=False):
    """
    Basic preprocessing to help OCR:
    - convert to grayscale
    - resize
    - blur slightly
    - threshold
    - optional inversion (useful when text is light on dark)
    - optional Otsu binarization (sometimes better for clean, high-contrast text)
    """
    if roi_img is None or roi_img.size == 0:
        raise ValueError("Cannot OCR an empty crop; check the ROI coordinates.")
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    # Upscale for better OCR resolution
    scale_factor = 2.0
    gray = cv2.resize(
        gray,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_CUBIC,
    )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Adaptive threshold
    if use_otsu:
        _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        thr = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )
    if invert:
        thr = cv2.bitwise_not(thr)
    return thr


def ocr_telemetry(roi_img, config=TESSERACT_CONFIG, invert=False, use_otsu=False):
    """
    Run Tesseract on a telemetry ROI image and return raw text.
    """
    processed = preprocess_roi(roi_img, invert=invert, use_otsu=use_otsu)
    try:
        text = pytesseract.image_to_string(processed, config=config, timeout=OCR_TIMEOUT_SEC)
    except (RuntimeError, pytesseract.TesseractNotFoundError) as exc:
        print(f"[WARN] Tesseract could not read this crop: {exc}")
        return ""
    # Clean up some typical artifacts
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ocr_time_robust(roi_img):
    """Prefer a valid clock reading over longer OCR noise."""
    attempts = []
    for use_otsu in (True, False):
        text = ocr_telemetry(roi_img, config=TIME_TESSERACT_CONFIG,
                             invert=True, use_otsu=use_otsu)
        attempts.append(text)
        if parse_telemetry_text(text, origin="time")["time_str"] is not None:
            return text
    return attempts[0]


def _candidate_value(text, origin):
    parsed = sanitize_parsed(parse_telemetry_text(text, origin=origin))
    key = {"speed": "velocity", "velocity2": "velocity",
           "altitude": "altitude", "altitude2": "altitude",
           "acceleration": "accel_g"}.get(origin, "velocity")
    return parsed[key]


def _best_numeric_candidate(candidates, origin="speed", families=None):
    """Vote across preprocessing families, not repeated inversions of one mask.

    Ties keep the first valid candidate (Otsu in the extraction pipeline).
    """
    if families is None:
        families = range(len(candidates))
    votes = {}
    valid = []
    for text, family in zip(candidates, families):
        value = _candidate_value(text, origin)
        if value is not None:
            valid.append((text, value))
            votes.setdefault(value, set()).add(family)
    if not valid:
        return ""
    return max(valid, key=lambda item: len(votes[item[1]]))[0]


def sanitize_parsed(parsed):
    """Drop values that fall outside reasonable ranges."""
    cleaned = dict(parsed)
    v = cleaned.get("velocity")
    if v is not None and not (VEL_KMH_MIN <= v <= VEL_KMH_MAX):
        cleaned["velocity"] = None
    a = cleaned.get("altitude")
    if a is not None and not (ALT_KM_MIN <= a <= ALT_KM_MAX):
        cleaned["altitude"] = None
    g = cleaned.get("accel_g")
    if g is not None and not (ACC_G_MIN <= g <= ACC_G_MAX):
        cleaned["accel_g"] = None
    return cleaned


def filter_series_outliers(s, window=5, thresh=5.0):
    """Hampel filter with deviations measured against each window's median.

    Only full windows of finite readings are filtered, preserving short runs
    and endpoints instead of classifying the ends of a ramp as OCR spikes.
    """
    if window < 3 or window % 2 == 0 or thresh <= 0:
        raise ValueError("Use an odd window >= 3 and a positive outlier threshold.")
    s = pd.to_numeric(s, errors="coerce").astype(float)
    s = s.replace([np.inf, -np.inf], np.nan)
    rolling = s.rolling(window, center=True, min_periods=window)
    med = rolling.median()
    mad = rolling.apply(lambda values: np.median(np.abs(values - np.median(values))), raw=True)
    tolerance = thresh * 1.4826 * mad + 1e-6
    return s.mask((s - med).abs() > tolerance)


def ocr_gauge_robust(roi_img, origin="speed"):
    """Choose valid, agreeing gauge readings, with extra passes on disagreement."""
    candidates = []
    for invert in (True, False):
        for use_otsu in (True, False):
            candidates.append(ocr_telemetry(roi_img, config=TESSERACT_CONFIG,
                                             invert=invert, use_otsu=use_otsu))
            if len(candidates) == 2:
                values = [_candidate_value(text, origin) for text in candidates]
                if values[0] is not None and values[0] == values[1]:
                    return candidates[0]
    return _best_numeric_candidate(candidates, origin, families=["otsu", "adaptive"] * 2)


class PaddleOCRFallback:
    """Load a crop recognizer on the first failed reading and reuse it."""

    def __init__(self):
        self.model = None
        self.load_failed = False

    def __call__(self, roi_img):
        if roi_img is None or roi_img.size == 0 or self.load_failed:
            return ""
        if self.model is None:
            try:
                os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PADDLE_OCR_CACHE_DIR))
                # Cached weights work offline; avoid probing every download host.
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                from paddleocr import TextRecognition
                print(f"[INFO] Loading PaddleOCR fallback: {PADDLE_OCR_MODEL}", flush=True)
                self.model = TextRecognition(model_name=PADDLE_OCR_MODEL, device="cpu")
            except Exception as exc:
                self.load_failed = True
                print(f"[WARN] PaddleOCR fallback unavailable: {exc}. "
                      "Install requirements-ocr.txt; unresolved readings need manual input.")
                return ""
        try:
            # Keep color/antialiasing; PaddleOCR handles resizing and normalization.
            results = self.model.predict(input=roi_img, batch_size=1)
            for result in results:
                score = float(result["rec_score"])
                if np.isfinite(score) and PADDLE_OCR_MIN_CONFIDENCE <= score <= 1:
                    return re.sub(r"\s+", " ", result["rec_text"]).strip()
                print(f"[WARN] PaddleOCR confidence {score:.3f} is too low for automatic acceptance.")
        except Exception as exc:
            print(f"[WARN] PaddleOCR could not read this crop: {exc}")
        return ""


def show_debug(frame, roi_images, roi_texts, parsed_data, frame_idx, rois):
    """Display the current sampled frame with ROI boxes, cropped ROIs, and extracted text."""
    frame_vis = frame.copy()
    for name, roi in rois.items():
        (y1, x1) = roi["yx1"]
        (y2, x2) = roi["yx2"]
        cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame_vis, name, (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
    cv2.putText(
        frame_vis, f"Frame {frame_idx}", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
    )

    # Overlay parsed telemetry summary on the frame.
    overlay_lines = []
    time_primary = parsed_data.get("time", {}).get("time_str")
    if time_primary:
        overlay_lines.append(f"Time: {time_primary}")
    if parsed_data.get("speed", {}).get("velocity") is not None:
        overlay_lines.append(
            f"Speed (km/h): {parsed_data.get('speed', {}).get('velocity')}"
        )
    if parsed_data.get("altitude", {}).get("altitude") is not None:
        overlay_lines.append(
            f"Altitude (km): {parsed_data.get('altitude', {}).get('altitude')}"
        )
    if parsed_data.get("acceleration", {}).get("accel_g") is not None:
        overlay_lines.append(
            f"Accel (g): {parsed_data.get('acceleration', {}).get('accel_g')}"
        )
    y_text = 70
    for line in overlay_lines:
        cv2.putText(
            frame_vis, line, (20, y_text),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2
        )
        y_text += 25

    # Resize preview to fit screen if needed.
    h, w = frame_vis.shape[:2]
    scale = min(PREVIEW_MAX_WIDTH / w, PREVIEW_MAX_HEIGHT / h, 1.0)
    display_frame = frame_vis
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        display_frame = cv2.resize(frame_vis, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"[DEBUG] Preview resized to {new_w}x{new_h} for display.")

    cv2.imshow("Sampled frame", display_frame)
    for name, img in roi_images.items():
        cv2.imshow(f"ROI - {name}", img)

    # Also show raw OCR text for each ROI in its own window (white image with black text).
    for name, text in roi_texts.items():
        canvas = 255 * np.ones((120, 400, 3), dtype=np.uint8)
        cv2.putText(
            canvas, text[:200], (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )
        cv2.imshow(f"OCR - {name}", canvas)

    key = cv2.waitKey(DEBUG_SHOW_DELAY_MS) & 0xFF
    # Press 'q' to stop debugging early.
    return key == ord('q')


# ========== PARSING TELEMETRY TEXT ==========

TIME_REGEX = re.compile(
    r"(?:(T)\s*([+-])\s*)?(\d{1,2})\s*:\s*([0-5]\d)\s*:\s*([0-5]\d)",
    re.IGNORECASE,
)
NUMBER_PATTERN = r"[+-]?(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?:\.\d+)?"
GAUGE_UNITS = {"velocity": r"(?:km\s*/\s*h)?", "altitude": r"(?:km)?", "accel_g": r"g?"}


def parse_telemetry_text(text, origin=None):
    """Parse a whole gauge value or HH:MM:SS timer; reject ambiguous noise.

    Gauge values accept signs, arbitrary decimal precision and thousands
    separators. Stage 2 uses the same units as the corresponding stage 1 ROI.
    """
    result = {"time_str": None, "velocity": None, "altitude": None, "accel_g": None}
    text = text.strip().replace("\u2212", "-")
    if origin in (None, "", "time"):
        match = TIME_REGEX.fullmatch(text)
        if match:
            prefix = f"T{match[2]}" if match[1] else ""
            result["time_str"] = f"{prefix}{int(match[3]):02d}:{match[4]}:{match[5]}"
            return result
    fields = {"speed": ("velocity",), "velocity2": ("velocity",),
              "altitude": ("altitude",), "altitude2": ("altitude",),
              "acceleration": ("accel_g",)}
    keys = fields.get(origin, ()) if origin else GAUGE_UNITS
    for key in keys:
        match = re.fullmatch(rf"({NUMBER_PATTERN})\s*{GAUGE_UNITS[key]}", text, re.IGNORECASE)
        if match:
            result[key] = float(match[1].replace(",", "").replace(" ", ""))
    return result


# ========== MAIN EXTRACTION LOOP ==========

METRIC_SOURCES = {
    "velocity1_kmh": ("speed", "velocity"),
    "altitude1_km": ("altitude", "altitude"),
    "acceleration1_g": ("acceleration", "accel_g"),
    "velocity2_kmh": ("velocity2", "velocity"),
    "altitude2_km": ("altitude2", "altitude"),
    "velocity3_kmh": ("speed", "velocity"),
    "altitude3_km": ("altitude", "altitude"),
}
CSV_COLUMNS = ["t_video_sec", "time_str_primary", *METRIC_SOURCES]
PHASE_COLUMNS = {
    'stage1': ('velocity1_kmh', 'altitude1_km', 'acceleration1_g'),
    'stage2': ('velocity2_kmh', 'altitude2_km'),
    'booster': ('velocity3_kmh', 'altitude3_km'),
}


def phase_metrics(parsed_data, time_sec, separation_sec, recovery_mode, *, landing_sec=START_PHASE3_SEC):
    """Route gauges into the three CSV phase groups, leaving inactive ones blank."""
    after_separation = separation_sec is not None and time_sec >= separation_sec
    after_landing = landing_sec is not None and time_sec >= landing_sec
    phases = ('stage2',) if after_separation or after_landing else ('stage1',)
    if after_separation and not after_landing and normalize_recovery_mode(recovery_mode) != 'EXP':
        phases += ('booster',)
    values = dict.fromkeys(METRIC_SOURCES)
    for phase in phases:
        for column in PHASE_COLUMNS[phase]:
            origin, key = METRIC_SOURCES[column]
            values[column] = parsed_data.get(origin, {}).get(key)
    return values

SANITY_FIELDS = {
    "speed": ("velocity", "km/h", VEL_KMH_MIN, VEL_KMH_MAX),
    "velocity2": ("velocity", "km/h", VEL_KMH_MIN, VEL_KMH_MAX),
    "altitude": ("altitude", "km", ALT_KM_MIN, ALT_KM_MAX),
    "altitude2": ("altitude", "km", ALT_KM_MIN, ALT_KM_MAX),
    "acceleration": ("accel_g", "g", ACC_G_MIN, ACC_G_MAX),
    "time": ("time_str", "T+HH:MM:SS or T-HH:MM:SS", None, None),
}


def _mission_seconds(time_str):
    """Convert an already parsed broadcast timer, including countdown signs."""
    seconds = sum(int(part) * scale for part, scale in
                  zip(time_str.removeprefix("T+").removeprefix("T-").split(":"),
                      (3600, 60, 1)))
    return -seconds if time_str.startswith("T-") else seconds


def _sanity_issue(origin, value, time_sec, history, parsed_data):
    """Return a reason for an invalid reading, or None when it is plausible."""
    key, unit, lower, upper = SANITY_FIELDS[origin]
    if value is None:
        return "OCR did not produce a valid value"
    if origin != "time" and (not np.isfinite(value) or not lower <= value <= upper):
        return f"value must be finite and between {lower} and {upper} {unit}"
    previous = history.get(origin, [])
    if not previous:
        return None
    last_time, last_value = previous[-1]
    dt = time_sec - last_time
    if dt <= 0:
        return "video time did not advance from the last valid sample"
    if origin == "time":
        delta = _mission_seconds(value) - _mission_seconds(last_value)
        if delta < 0 or abs(delta - dt) > TIME_TOLERANCE_SEC:
            return f"timer advanced {delta:g}s while video advanced {dt:g}s"
    elif origin in ("speed", "velocity2"):
        acceleration_g = abs(value - last_value) / (3.6 * dt * STANDARD_GRAVITY_MPS2)
        if acceleration_g >= MAX_ACCELERATION_G:
            return f"speed change implies {acceleration_g:.2f}g (must be < {MAX_ACCELERATION_G:g}g)"
    elif origin == "acceleration":
        rate = abs(value - last_value) / dt
        if rate >= MAX_ACCEL_CHANGE_G_PER_SEC:
            return f"acceleration changed {rate:.2f}g/s (must be < {MAX_ACCEL_CHANGE_G_PER_SEC:g}g/s)"
    else:
        speed_origin = "velocity2" if origin == "altitude2" else "speed"
        speed = parsed_data.get(speed_origin, {}).get("velocity")
        if speed is not None:
            # Altitude cannot move faster than the vehicle. The acceleration
            # allowance bounds speed variation within the sampling interval.
            max_change = (speed / 3.6 * dt +
                          0.5 * MAX_ACCELERATION_G * STANDARD_GRAVITY_MPS2 * dt**2) / 1000
            if abs(value - last_value) > max_change + ALTITUDE_RESOLUTION_KM:
                return f"altitude changed {abs(value - last_value):g} km, beyond the vehicle speed/10g bound"
        if len(previous) >= 2:
            earlier_time, earlier_value = previous[-2]
            previous_dt = last_time - earlier_time
            vertical_speed = (value - last_value) * 1000 / dt
            previous_speed = (last_value - earlier_value) * 1000 / previous_dt
            # These average vertical speeds belong to interval midpoints.
            midpoint_dt = (dt + previous_dt) / 2
            # Each altitude is rounded to the nearest display increment.
            rounding_error = ALTITUDE_RESOLUTION_KM * 1000 * (1 / dt + 1 / previous_dt)
            acceleration_g = max(0, abs(vertical_speed - previous_speed) - rounding_error) / (
                midpoint_dt * STANDARD_GRAVITY_MPS2)
            if acceleration_g >= MAX_ACCELERATION_G:
                return f"altitude trend implies {acceleration_g:.2f}g after rounding allowance (must be < {MAX_ACCELERATION_G:g}g)"
    return None


@contextmanager
def correction_roi_preview(origin, roi_img, ocr_text, time_sec, frame_idx):
    """Keep the relevant, enlarged gauge visible until its correction is entered."""
    if roi_img is None:
        yield
        return
    height, width = roi_img.shape[:2]
    scale = min(800 / width, 220 / height)
    enlarged = cv2.resize(roi_img, (round(width * scale), round(height * scale)),
                          interpolation=cv2.INTER_NEAREST)
    preview = np.full((enlarged.shape[0] + 110, max(640, enlarged.shape[1] + 20), 3),
                      255, dtype=np.uint8)
    preview[60:60 + enlarged.shape[0], 10:10 + enlarged.shape[1]] = enlarged
    cv2.putText(preview, f"{origin} | video {time_sec:.3f}s | frame {frame_idx}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(preview, f"OCR: {ocr_text[:80]}", (10, preview.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    window = f"Manual correction - {origin}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(window, preview)
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
        # imshow schedules drawing; pump GUI events before blocking on input.
        cv2.waitKey(100)
        print(f"[INFO] Read the gauge in '{window}', then enter its value in the terminal.")
        yield
    finally:
        cv2.destroyWindow(window)
        cv2.waitKey(1)


def validate_telemetry_sample(parsed_data, roi_texts, time_sec, frame_idx, history, *,
                              roi_images=None, fallback_ocr=None, fallback_texts=None):
    """Retry bad gauges with a second reader before asking for a manual reading.

    A manual reading must parse and satisfy the absolute range. It can override
    a continuity warning, since a user may confirm a real broadcast discontinuity.
    Only active ROIs are checked; absent stage 2/acceleration gauges stay missing.
    """
    # Check speeds first, so altitude bounds use corrected speed readings.
    for origin, (key, unit, _, _) in SANITY_FIELDS.items():
        if origin not in parsed_data:
            continue
        value = parsed_data[origin].get(key)
        issue = _sanity_issue(origin, value, time_sec, history, parsed_data)
        roi_img = (roi_images or {}).get(origin)
        if issue and fallback_ocr is not None and roi_img is not None:
            print(f"[INFO] Tesseract failed at video {time_sec:.3f}s, frame {frame_idx}: "
                  f"{origin}; {issue}. Trying PaddleOCR.", flush=True)
            fallback_text = fallback_ocr(roi_img)
            if fallback_texts is not None:
                fallback_texts[origin] = fallback_text
            replacement = parse_telemetry_text(fallback_text, origin=origin)
            fallback_value = replacement[key]
            fallback_issue = _sanity_issue(origin, fallback_value, time_sec, history, parsed_data)
            if fallback_issue is None:
                parsed_data[origin] = replacement
                value, issue = fallback_value, None
                print(f"[INFO] Accepted PaddleOCR {origin}: {value} {unit}.")
            else:
                print(f"[WARN] PaddleOCR {origin}: {fallback_text!r}; {fallback_issue}.")
        if issue:
            previous = history.get(origin, [])
            print(f"[SANITY] Paused at video {time_sec:.3f}s, frame {frame_idx}: {origin}")
            print(f"  OCR: {roi_texts.get(origin, '')!r}; parsed: {value!r}; {issue}.")
            if previous:
                last_time, last_value = previous[-1]
                print(f"  Last valid: {last_value} {unit} at video {last_time:.3f}s.")
            with correction_roi_preview(origin, roi_img,
                                        roi_texts.get(origin, ""), time_sec, frame_idx):
                while True:
                    try:
                        entered = input(f"Enter the correct {origin} ({unit}): ")
                    except EOFError as exc:
                        raise RuntimeError("Manual correction requires terminal input; rerun in an interactive terminal.") from exc
                    replacement = parse_telemetry_text(entered, origin=origin)
                    value = replacement[key]
                    # Manual confirmation overrides only the continuity check.
                    issue = _sanity_issue(origin, value, time_sec, {}, parsed_data)
                    if issue is None:
                        parsed_data[origin] = replacement
                        print(f"[INFO] Accepted manual {origin}: {value}; continuing extraction.")
                        break
                    print(f"[SANITY] Invalid manual value: {issue}. Please try again.")
        history[origin] = (history.get(origin, []) + [(time_sec, value)])[-2:]


def clean_telemetry_rows(rows):
    """Filter each output metric once so rejected stage 2 values stay missing."""
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    for col in METRIC_SOURCES:
        df[col] = filter_series_outliers(df[col])
    return df.dropna(subset=list(METRIC_SOURCES), how="all").reset_index(drop=True)


def extract_telemetry_to_csv(start_time_sec=None, end_time_sec=None, *,
                             video_path=None, output_dir=None, sample_fps=None,
                             separation_sec=START_SEP_SEC, debug=None, save_raw=False,
                             recovery_mode=None, video_time_offset=0., landing_sec=START_PHASE3_SEC,
                             first_frame=None):
    """Extract an inclusive video segment into three numbered phase groups.

    Sample times are anchored to the requested start frame without accumulating
    frame-rounding drift. Routine GUI previews are opt-in; manual corrections
    always show the relevant gauge crop. Raw OCR can be saved separately
    for diagnosis. Every active gauge is checked against its last valid readings;
    failed checks retry the crop with PaddleOCR. Only if both readers fail the
    checks does extraction pause for a manual reading in the terminal.
    Stage one ends at separation_sec; upper stage and booster then share rows.
    At landing_sec, phase 3 switches to upper-stage gauges only and stops booster
    readings and correction prompts. Its measurements still populate stage two.
    EXP skips booster gauges after separation, leaving phase-three values blank.
    Start/end seek within the local file. video_time_offset restores a downloaded
    clip's broadcast timestamps for phase routing, sanity checks and CSV output.
    first_frame overrides the start time with a zero-based local frame index.
    The first sample's time_str_primary is 00:00:00, with exactly one second
    added per extracted sample, independent of timer OCR and sampling rate.
    """
    recovery_mode = normalize_recovery_mode(recovery_mode)
    validate_phase_times(separation_sec, landing_sec)
    video_path = Path(VIDEO_FILENAME if video_path is None else video_path)
    output_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)
    sample_fps = SAMPLE_FPS if sample_fps is None else sample_fps
    debug = DEBUG_SHOW_SAMPLES if debug is None else debug
    start_time_sec = 0.0 if start_time_sec is None else start_time_sec
    if not np.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample FPS must be finite and greater than zero.")
    if first_frame is not None and (isinstance(first_frame, bool)
                                    or not isinstance(first_frame, (int, np.integer))
                                    or first_frame < 0):
        raise ValueError("First frame must be a nonnegative integer (zero-based).")
    for label, value in (("Start", start_time_sec), ("End", end_time_sec),
                         ("Separation", separation_sec), ("Video offset", video_time_offset)):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"{label} time must be finite and nonnegative.")
    if first_frame is None and end_time_sec is not None and end_time_sec < start_time_sec:
        raise ValueError("End time is before start time.")

    cap = cv2.VideoCapture(str(video_path))
    rows = []
    history = {}
    fallback_ocr = PaddleOCRFallback()
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video reports an invalid FPS: {fps}")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total_frames = int(count) if np.isfinite(count) and count > 0 else None
        # Start on the first frame at or after the requested timestamp.
        start_frame = int(np.ceil(start_time_sec * fps)) if first_frame is None else int(first_frame)
        end_frame = int(np.floor(end_time_sec * fps)) if end_time_sec is not None else None
        if end_frame is not None and end_frame < start_frame:
            raise ValueError("End time is before the first frame.")
        if total_frames is not None:
            if start_frame >= total_frames:
                raise ValueError("Start time is beyond the end of the video.")
            end_frame = min(end_frame, total_frames - 1) if end_frame is not None else total_frames - 1
        if start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise RuntimeError("Could not seek to the requested start frame.")
        effective_fps = min(sample_fps, fps)
        print(f"[INFO] Video FPS: {fps:.3f}; sampling at {effective_fps:.3f} Hz")
        print(f"[INFO] Recovery mode: {recovery_mode}")
        print(f"[INFO] First frame: {start_frame} = 00:00:00; timetags advance 1 s per sample")
        frame_idx = next_sample = start_frame
        sample_idx = 0
        while end_frame is None or frame_idx <= end_frame:
            # Avoid converting/copying skipped frames into Python arrays.
            if not cap.grab():
                break
            if frame_idx == next_sample:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise RuntimeError(f"Could not decode sampled frame {frame_idx}.")
                time_sec = frame_idx / fps + video_time_offset
                current_rois = rois_at_time(frame.shape, time_sec, separation_sec, recovery_mode,
                                            landing_sec=landing_sec)
                roi_images, roi_texts, parsed_data = {}, {}, {}
                for name, roi in current_rois.items():
                    if name == "time":
                        continue  # Timetags are generated from the sample index.
                    y1, x1 = roi["yx1"]
                    y2, x2 = roi["yx2"]
                    roi_img = frame[y1:y2, x1:x2]
                    roi_images[name] = roi_img
                    text = ocr_gauge_robust(roi_img, origin=name)
                    roi_texts[name] = text
                    parsed_data[name] = parse_telemetry_text(text, origin=name)
                hours, remainder = divmod(sample_idx, 3600)
                minutes, seconds = divmod(remainder, 60)
                timetag = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                parsed_data["time"] = {"time_str": timetag}
                # Show the paused sample/crops before any terminal prompt.
                stop_requested = debug and show_debug(
                    frame, roi_images, roi_texts, parsed_data, frame_idx, current_rois)
                fallback_texts = {}
                # Only OCR gauges need validation; the generated clock is exact.
                gauge_data = {name: data for name, data in parsed_data.items() if name != "time"}
                validate_telemetry_sample(gauge_data, roi_texts, time_sec, frame_idx, history,
                                          roi_images=roi_images, fallback_ocr=fallback_ocr,
                                          fallback_texts=fallback_texts)
                parsed_data.update(gauge_data)
                row = {"frame_idx": frame_idx, "t_video_sec": time_sec,
                       "time_str_primary": timetag}
                row.update(phase_metrics(parsed_data, time_sec, separation_sec, recovery_mode,
                                         landing_sec=landing_sec))
                summary = ", ".join(
                    f"{name}={value}" for name, value in row.items()
                    if name not in ("frame_idx", "t_video_sec") and value is not None)
                print(f"[INFO] Frame {frame_idx} | video {time_sec:.3f}s | {summary}", flush=True)
                row.update({f"raw_{name}": text for name, text in roi_texts.items()})
                row.update({f"paddle_{name}": text for name, text in fallback_texts.items()})
                rows.append(row)
                sample_idx += 1
                next_sample = start_frame + round(sample_idx * fps / effective_fps)
                if sample_idx % 50 == 0:
                    print(f"[INFO] Processed {sample_idx} samples (video {time_sec:.1f}s)")
                if stop_requested:
                    print("[INFO] Stopped by user; saving the extracted samples.")
                    break
            frame_idx += 1
    finally:
        cap.release()
        if debug:
            cv2.destroyAllWindows()

    if not rows:
        raise ValueError("No frames sampled; check the video and requested time range.")
    # The online checks already validated every reading. A second median filter
    # could silently remove a manually confirmed value, so preserve them all.
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    if save_raw:
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / f"{video_path.stem}_raw.csv"
        pd.DataFrame(rows).to_csv(raw_path, index=False)
        print(f"[INFO] Saved raw OCR to: {raw_path}")
    if df.empty:
        raise RuntimeError("No valid telemetry found; preview the crops and check the broadcast layout.")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / video_path.with_suffix(".csv").name
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved {len(df)} telemetry rows to: {csv_path}")
    return df


def plot_extracted_data(df, *, output_dir=None, show=True):
    """
    Plot altitude, speed, and acceleration over video time.
    Saves a PNG next to the CSV.
    """
    if df is None or df.empty:
        print("[INFO] No data to plot.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    t = df["t_video_sec"] - df["t_video_sec"].min()

    def _plot(ax, y_col, label, color):
        mask = t.notna() & df[y_col].notna()
        if mask.any():
            ax.plot(t[mask], df[y_col][mask],'-o', label=label, color=color)
            return True
        return False

    # Upper stage and booster return are concurrent after stage separation.
    ax_speed = axes[0]
    speed_plotted = []
    speed_plotted.append(_plot(ax_speed, "velocity1_kmh", "Stage 1 Velocity (km/h)", "tab:green"))
    speed_plotted.append(_plot(ax_speed, "velocity2_kmh", "Stage 2 Velocity (km/h)", "tab:olive"))
    speed_plotted.append(_plot(ax_speed, "velocity3_kmh", "Booster Return Velocity (km/h)", "tab:blue"))
    ax_speed.set_ylabel("Speed (km/h)")
    if any(speed_plotted):
        ax_speed.legend()
    ax_speed.grid(True, alpha=0.3)

    # Altitude for each vehicle phase.
    ax_alt = axes[1]
    alt_plotted = []
    alt_plotted.append(_plot(ax_alt, "altitude1_km", "Stage 1 Altitude (km)", "tab:purple"))
    alt_plotted.append(_plot(ax_alt, "altitude2_km", "Stage 2 Altitude (km)", "tab:pink"))
    alt_plotted.append(_plot(ax_alt, "altitude3_km", "Booster Return Altitude (km)", "tab:blue"))
    ax_alt.set_ylabel("Altitude (km)")
    if any(alt_plotted):
        ax_alt.legend()
    ax_alt.grid(True, alpha=0.3)

    # Acceleration
    ax_acc = axes[2]
    acc_plotted = _plot(ax_acc, "acceleration1_g", "Stage 1 Acceleration (g)", "tab:red")
    if acc_plotted:
        ax_acc.legend()
    ax_acc.set_ylabel("Acceleration (g)")
    ax_acc.set_xlabel("Time since first extracted sample (s)")
    ax_acc.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "falcon9_telemetry_COSMO_SSO.png"
    fig.savefig(plot_path, dpi=150)
    print(f"[INFO] Saved plot to: {plot_path}")
    if show:
        plt.show()
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Existing local video; otherwise download the configured broadcast interval")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start", "--t1", type=float, default=START_TIME_SEC, help="Original broadcast start time in seconds")
    parser.add_argument("--end", "--t2", type=float, default=END_TIME_SEC, help="Original broadcast end time in seconds")
    parser.add_argument("--first-frame", type=int, default=FIRST_FRAME,
                        help="Zero-based local video frame assigned 00:00:00; overrides --start for extraction")
    parser.add_argument("--separation", type=float, default=START_SEP_SEC,
                        help="Video time ending stage 1 and starting upper-stage/booster columns")
    parser.add_argument("--landing", "--phase3-start", type=float, default=START_PHASE3_SEC,
                        help="Original video time when phase 3 begins after booster landing (seconds)")
    parser.add_argument("--sample-fps", type=float, default=SAMPLE_FPS)
    parser.add_argument("--recovery-mode", "--recovery", type=str.upper,
                        choices=RECOVERY_MODES, default=RECOVERY_MODE,
                        help="Recovery type; EXP skips booster telemetry after separation")
    parser.add_argument("--debug", default=False, action="store_true", help="Show OCR windows; q stops extraction")
    parser.add_argument("--preview", default=False, action="store_true", help="Preview crop rectangles and exit")
    parser.add_argument("--save-raw", action="store_true", help="Also save raw OCR readings")
    parser.add_argument("--no-plot", default=True, action="store_true", help="Skip plotting for headless runs")
    args = parser.parse_args(argv)
    validate_phase_times(args.separation, args.landing)
    video_path = Path(VIDEO_FILENAME) if args.video is None else args.video
    if args.video is None and not video_path.is_file():
        download_start = args.start
        if args.first_frame is None and not args.preview and args.start is not None:
            download_start = max(0., args.start - 0.5)
        offset = download_video(download_start, args.end)
    else:
        print(f"[INFO] Using existing local video: {video_path}")
        info = video_clip_info(video_path)
        offset = float(info['start']) if info else 0.
    start = (0. if args.start is None else args.start) - offset
    end = None if args.end is None else args.end - offset
    if args.first_frame is not None:
        start = 0.  # The local frame index takes precedence over --start.
    if start < 0:
        raise ValueError(f"Requested start is before the beginning of this clip ({offset:g} s).")
    if args.first_frame is not None:
        if args.first_frame < 0:
            raise ValueError("First frame must be nonnegative (zero-based).")
        if args.preview:
            cap = cv2.VideoCapture(str(video_path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
                    raise ValueError("Could not read video FPS for first-frame preview.")
                start = args.first_frame / fps
            finally:
                cap.release()
    if args.preview:
        show_sample_frame(start, video_path=video_path, separation_sec=args.separation,
                          recovery_mode=args.recovery_mode, video_time_offset=offset, landing_sec=args.landing)
        return
    if args.first_frame is None:
        args.first_frame = choose_zero_frame(video_path, start, video_time_offset=offset)
        if args.first_frame is None:
            print("[INFO] Time-zero selection cancelled; extraction skipped.")
            return
    df = extract_telemetry_to_csv(start, end, video_path=video_path,
                                  output_dir=args.output_dir, sample_fps=args.sample_fps,
                                  separation_sec=args.separation, debug=args.debug, save_raw=args.save_raw,
                                  recovery_mode=args.recovery_mode, video_time_offset=offset, landing_sec=args.landing,
                                  first_frame=args.first_frame)
    if not args.no_plot:
        plot_extracted_data(df, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
