import csv
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from .metrics import overlap_scores


def prepare_train_dataset(csv_path, train_dir, masks_dir, output_dir):
    """Prépare un nouveau dataset YOLO à partir des annotations DONE."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Le dataset existe déjà : {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dataset = Path(temp) / "dataset"
        images, masks = dataset / "images", dataset / "masks"
        images.mkdir(parents=True)
        masks.mkdir()
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["LABEL_STATE"].strip().upper() == "DONE":
                    name = row["NAME"].strip()
                    copy2(Path(train_dir) / name, images)
                    copy2(Path(masks_dir) / f"{Path(name).stem}_mask.png", masks)

        pending, _ = prepare_labels(dataset)
        (dataset / "labels").mkdir()
        for label, polygon in pending.items():
            label.write_text(polygon, encoding="utf-8")
        dataset.rename(output)


def remove_empty_masks(dataset_dir, dry_run=False):
    """Move images whose mask is empty, with that mask, to dataset_dir/excluded/.

    Moving instead of deleting keeps the operation reversible. Returns the names concerned.
    """
    dataset = Path(dataset_dir)
    excluded = dataset / "excluded"
    removed = []
    for mask in sorted((dataset / "masks").glob("*_mask.png")):
        raw = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Masque illisible : {mask}")
        if raw.any():
            continue
        image = dataset / "images" / (mask.name.removesuffix("_mask.png") + ".png")
        removed.append(image.name)
        if dry_run:
            continue
        for path, kind in ((image, "images"), (mask, "masks")):
            if path.exists():
                (excluded / kind).mkdir(parents=True, exist_ok=True)
                path.rename(excluded / kind / path.name)
    action = "à exclure" if dry_run else "déplacées dans excluded/"
    print(f"{len(removed)} image(s) à masque vide {action} : {', '.join(removed)}")
    return removed


def read_binary_png(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f'Masque PNG illisible : {path}')
    # Grayscale PNGs can be stored as RGB with three identical channels.
    # Extracting one channel preserves the original pixel values exactly.
    if raw.ndim == 3 and raw.shape[2] == 3:
        if (np.array_equal(raw[:, :, 0], raw[:, :, 1])
                and np.array_equal(raw[:, :, 0], raw[:, :, 2])):
            raw = raw[:, :, 0]
            
    if raw.ndim != 2:
        raise ValueError(f'Masque attendu en niveaux de gris (2D ou RGB à canaux identiques) : {path}')
    # Same binarization and topology checks as workspace/new_dataset.ipynb.
    # Grayscale edge pixels are allowed in uint8 PNG annotations.
    if raw.dtype != np.uint8:
        raise ValueError(f'Masque attendu en niveaux de gris 8 bits : {path}')
    threshold = 0 if raw.max() <= 1 else 127
    mask = raw > threshold
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255,
                                   cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise ValueError(f'Un disque rempli sans trou attendu : {path}, {len(contours)} contours')
    if len(contours[0]) < 3 or cv2.contourArea(contours[0]) <= 0:
        raise ValueError(f'Masque dégénéré : {path}')
    return mask



def prepare_labels(dataset):
    images = sorted((dataset / "images").glob("*.png"))
    masks = dataset / "masks"
    labels = dataset / "labels"
    expected = {image.stem for image in images}
    if not expected or {p.name for p in masks.glob("*.png")} != {s + "_mask.png" for s in expected}:
        raise ValueError("Images et masques PNG doivent correspondre exactement.")
    existing = {p.stem for p in labels.glob("*.txt")}
    if existing - expected:
        raise ValueError("Labels sans image correspondante.")
    pending, consistency = {}, []
    for image in images:
        name = image.name
        ref = read_binary_png(masks / (image.stem + "_mask.png"))
        raw = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape[:2] != ref.shape:
            raise ValueError(f"Dimensions image/masque incompatibles : {name}")
        label = labels / (image.stem + ".txt")
        if label.exists():
            lines = label.read_text(encoding="utf-8-sig").splitlines()
        else:
            contours, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            polygon = contours[0].reshape(-1, 2) / np.array(ref.shape[::-1])
            lines = ["0 " + " ".join(f"{v:.6f}" for v in polygon.flat)]
            pending[label] = lines[0] + "\n"
        if len(lines) != 1:
            raise ValueError(f'Un polygone attendu : {name}')
        v = np.array([float(x) for x in lines[0].split()])
        if len(v) < 7 or (len(v)-1) % 2 or v[0] != 0 or not np.isfinite(v).all() or ((v[1:] < 0) | (v[1:] > 1)).any():
            raise ValueError(f'Polygone invalide : {name}')
        h, w = ref.shape
        xy = np.rint(v[1:].reshape(-1, 2) * [w, h]).astype(np.int32)
        xy[:, 0] = np.clip(xy[:, 0], 0, w-1)
        xy[:, 1] = np.clip(xy[:, 1], 0, h-1)
        poly = np.zeros((h, w), np.uint8)
        cv2.fillPoly(poly, [xy], 1)
        d, i = overlap_scores(poly.astype(bool), ref)
        consistency.append(dict(NAME=name, polygon_png_dice=d, polygon_png_iou=i))

    return pending, pd.DataFrame(consistency)
