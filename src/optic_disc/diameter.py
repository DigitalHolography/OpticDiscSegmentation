import cv2
import numpy as np


METHODS = {"bbox": "Boîte YOLO", "mask": "Masque", "ellipse": "Ellipse"}


def mask_area(mask):
    """Count foreground pixels in a binary mask."""
    return int(np.count_nonzero(mask))


def equivalent_diameter(area):
    """Diameter of a circle with the same area."""
    return float(2 * np.sqrt(area / np.pi))


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count == 1:
        return None, None, np.nan
    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    component = (labels == index).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # The extent is the distance between the first and last pixel centers.
    return component, contours[0], float(stats[index, cv2.CC_STAT_HEIGHT] - 1)


def ellipse_vertical_diameter(ellipse):
    """Project the full, rotated ellipse onto the original image's vertical axis."""
    _, (width, height), angle = ellipse
    angle = np.deg2rad(angle)
    return float(np.hypot(width * np.sin(angle), height * np.cos(angle)))


def measure_vertical_diameters(box, mask):
    diameters = dict.fromkeys(METHODS, np.nan)
    status = dict.fromkeys(METHODS, "missing_detection")
    contour = ellipse = None
    if box is None:
        return diameters, status, contour, ellipse

    x1, y1, x2, y2 = box
    if np.isfinite(box).all() and x2 > x1 and y2 > y1:
        diameters["bbox"] = float(y2 - y1)
        status["bbox"] = "ok"
    else:
        status["bbox"] = "invalid_box"

    if mask is None:
        status.update(mask="missing_mask", ellipse="missing_mask")
        return diameters, status, contour, ellipse
    _, contour, height = largest_component(mask)
    if contour is None:
        status.update(mask="empty_mask", ellipse="empty_mask")
        return diameters, status, contour, ellipse

    status["mask"] = "degenerate_mask"
    if height > 0:
        diameters["mask"] = height
        status["mask"] = "ok"
    status["ellipse"] = "degenerate_contour"
    points = np.unique(contour.reshape(-1, 2), axis=0)
    if len(points) >= 5 and cv2.contourArea(contour) > 0:
        try:
            fitted = cv2.fitEllipse(contour)
        except cv2.error:
            status["ellipse"] = "ellipse_fit_failed"
        else:
            center, axes, angle = fitted
            if np.isfinite((*center, *axes, angle)).all() and min(axes) > 0:
                ellipse = fitted
                diameters["ellipse"] = ellipse_vertical_diameter(ellipse)
                status["ellipse"] = "ok"
            else:
                status["ellipse"] = "invalid_ellipse"
    return diameters, status, contour, ellipse
