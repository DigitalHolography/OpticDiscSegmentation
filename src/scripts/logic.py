"""Optic disc inference and pixel geometry, without rendering or calibration."""

import math
from pathlib import Path


import cv2
import numpy as np
from tqdm.auto import tqdm


# ----- Structure of different returned types ----- #
DETECTION_DTYPE = np.dtype([("confidence", np.float64), ("box_xywh", np.float64, (4,))])
ELLIPSE_DTYPE = np.dtype([
    ("center_px", np.float64, (2,)), ("semi_axes_px", np.float64, (2,)),
    ("angle_deg", np.float64),
])
DISC_DTYPE = np.dtype([
    ("confidence", np.float64), ("box_xywh", np.float64, (4,)),
    ("width_px", np.float64), ("height_px", np.float64), ("vh_ratio", np.float64),
    ("ellipse", ELLIPSE_DTYPE),
])
PREDICTION_DTYPE = np.dtype([
    ("image_path", object), ("image_shape", np.int64, (2,)),
    ("status", "U32"), ("detections", object), ("selected_index", np.int64),
    ("disc", DISC_DTYPE), ("prediction_confidence", np.float64),
])




# ----- Value validation functions ----- #
def _confidence(value, name):
    """Validate a confidence threshold."""

    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _box(box_xywh):
    """Return a finite (4,) float array: center_x, center_y, width, height."""

    box = np.asarray(box_xywh, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box_xywh must contain four finite values")
    if np.any(box[2:] <= 0):
        raise ValueError("Box width and height must be positive")
    return box



# ----- Geometry from boxes information ----- #
def ellipse_from_box(box_xywh):
    """Return a shape-() ELLIPSE_DTYPE array without contour fitting.

    Fields: center_px (x, y), semi_axes_px (horizontal, vertical radii),
    and angle_deg (always zero). Coordinates and radii are in pixels."""

    cx, cy, width, height = _box(box_xywh)

    ellipse = np.zeros((), dtype=ELLIPSE_DTYPE)
    ellipse["center_px"] = (cx, cy)
    ellipse["semi_axes_px"] = (width / 2, height / 2)
    ellipse["angle_deg"] = 0.0

    return ellipse


def disc_from_detection(detection):
    """Return a shape-() DISC_DTYPE array from one DETECTION_DTYPE record.

    Fields: confidence, box_xywh, width_px, height_px,
    vh_ratio (height/width) and ellipse. All sizes are in pixels."""

    _, _, width, height = _box(detection["box_xywh"])

    disc = np.zeros((), dtype=DISC_DTYPE)
    disc["confidence"] = detection["confidence"]
    disc["box_xywh"] = detection["box_xywh"]
    disc["width_px"] = width
    disc["height_px"] = height
    disc["vh_ratio"] = height / width
    disc["ellipse"] = ellipse_from_box(detection["box_xywh"])

    return disc



# ----- Helper function to build result data ----- #
def _extract_detections(result):
    """Return an (N,) DETECTION_DTYPE array; N is zero when no boxes exist.

    Fields: confidence in [0, 1] and box_xywh containing
    (center_x, center_y, width, height) in original-image pixels."""

    if result.boxes is None or len(result.boxes) == 0:
        return np.empty(0, dtype=DETECTION_DTYPE)

    detections = np.empty(len(result.boxes), dtype=DETECTION_DTYPE)
    detections["confidence"] = result.boxes.conf.cpu().numpy()
    detections["box_xywh"] = result.boxes.xywh.cpu().numpy()
    return detections




# ----- main prediction function ----- #
def predict_optic_disc(model, image_path, prediction_confidence=0.25):
    """Infer once and return a shape-() PREDICTION_DTYPE array.

    Fields:
        image_path: Input path string stored in an object field.
        image_shape: Integer array (height, width).
        status: "no_detection" or "detected".
        detections: Variable-length DETECTION_DTYPE array in an object field.
            Retrieve it from this shape-() result with output["detections"][()].
        selected_index: Highest-confidence detection index, or -1 if absent.
        disc: DISC_DTYPE fields of the selected detection; all NaN if absent.
        prediction_confidence: Minimum confidence used by YOLO.

    Coordinates and sizes use original-image pixels. Invalid parameters,
    unreadable images or invalid boxes raise ValueError. Model errors propagate."""

    _confidence(prediction_confidence, "prediction_confidence")

    image_path = Path(image_path)
    if not image_path.is_file():
        raise ValueError(f"Image does not exist: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")


    # run detection
    results = model.predict(source=image, conf=prediction_confidence, verbose=False)
    detections = _extract_detections(results[0]) if results else np.empty(0, dtype=DETECTION_DTYPE)

    # Select the best detection if several
    index = int(np.argmax(detections["confidence"])) if len(detections) else -1

    # Building output
    output = np.zeros((), dtype=PREDICTION_DTYPE)
    output["image_path"] = str(image_path)
    output["image_shape"] = image.shape[:2]
    output["status"] = "no_detection"
    output["detections"][()] = detections
    output["selected_index"] = index
    output["prediction_confidence"] = prediction_confidence

    if index == -1:
        # Missing numerical data are NaN
        output["disc"] = np.full((), np.nan, dtype=DISC_DTYPE)
        return output

    output["disc"] = disc_from_detection(detections[index])
    output["status"] = "detected"

    return output



# ---- Apply prediction on temporal data ---- #
def predict_optic_disc_temporal(model, dir_path, prediction_confidence=0.25, nb_frames=8):
    """Return a (number_of_videos, nb_frames) PREDICTION_DTYPE array.

    Rows follow sorted video-directory names; columns follow 0000.png, etc.
    Each record has the fields documented in predict_optic_disc.
    Field access is vectorized: results["disc"]["height_px"].
    Missing files and prediction errors propagate."""

    root = Path(dir_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")

    videos_dir = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name)
    files_names = [f"{i:04d}.png" for i in range(nb_frames)]

    predictions = np.empty((len(videos_dir), nb_frames), dtype=PREDICTION_DTYPE)

    with tqdm(total=len(videos_dir) * nb_frames, desc="Inférence", unit="frame") as progress:
        for vid_idx, currdir in enumerate(videos_dir):
            progress.set_postfix(video=currdir.name)

            for frame_idx, currfile in enumerate(files_names):
                predictions[vid_idx, frame_idx] = predict_optic_disc(
                    model=model,
                    image_path=currdir / currfile,
                    prediction_confidence=prediction_confidence,
                )
                progress.update(1)

    return predictions
