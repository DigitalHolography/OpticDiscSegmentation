import numpy as np


def select_prediction(result, shape):
    """Select the highest-confidence detection and recover its native-resolution mask."""
    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    if not count:
        return None, np.nan, 0, None

    index = int(boxes.conf.argmax().item())
    confidence = float(boxes.conf[index].item())
    if result.masks is None:
        return index, confidence, count, None
    if len(result.masks.data) != count:
        raise ValueError("Le nombre de masques diffère du nombre de boîtes YOLO.")
    raw = result.masks.data[index].detach().cpu().numpy()
    if raw.shape != shape:
        raise ValueError(f"Dimensions du masque prédit {raw.shape} différentes de {shape}.")
    return index, confidence, count, raw > 0.5
