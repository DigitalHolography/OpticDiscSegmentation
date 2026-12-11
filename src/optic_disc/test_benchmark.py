"""Evaluate the final model once on the independent test set."""
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import importlib.metadata
import json
import platform

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from .dataset import prepare_labels
from .diameter import METHODS, largest_component, measure_vertical_diameters
from .metrics import measure_masks, summarize
from .paths import ROOT
from .predictions import select_prediction
from .test_report import write_test_report

# First three slots of the validated categorical palette (blue, orange, aqua).
SERIES = ["#257de0", "#f47230", "#00b894"]
REFERENCE_COLOR, PREDICTION_COLOR = "lime", "magenta"


def _read_test_set(test_dir, test_csv):
    images = sorted((test_dir / "images").glob("*.png"))
    if not images:
        raise FileNotFoundError(f"Aucune image PNG dans {test_dir / 'images'}")
    masks = {image.name: test_dir / "masks" / f"{image.stem}_mask.png" for image in images}
    missing = [name for name, mask in masks.items() if not mask.is_file()]
    if missing:
        raise FileNotFoundError(f"Masques absents pour {len(missing)} images, par exemple {missing[:3]}")

    if test_csv is None:
        # Without patient identities each image counts as its own patient.
        table = pd.DataFrame(dict(NAME=[i.name for i in images], PATIENT=[i.stem for i in images], SIDE=""))
    else:
        table = pd.read_csv(test_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if not {"NAME", "PATIENT", "SIDE"} <= set(table):
            raise ValueError(f"Colonnes NAME, PATIENT et SIDE requises : {test_csv}")
        if "LABEL_STATE" in table:
            table = table[table.LABEL_STATE.str.strip().str.upper().eq("DONE")]
        table = table[["NAME", "PATIENT", "SIDE"]].apply(lambda column: column.str.strip())
        table["PATIENT"] = table.PATIENT.str.upper()
        table["SIDE"] = table.SIDE.str.upper()
        if table.NAME.duplicated().any() or table[["NAME", "PATIENT"]].eq("").any().any():
            raise ValueError(f"Noms en double ou identifiants vides : {test_csv}")
        names = {image.name for image in images}
        if set(table.NAME) != names:
            raise ValueError(f"Le CSV et le dossier images diffèrent : {len(set(table.NAME) ^ names)} noms "
                             f"non appariés, par exemple {sorted(set(table.NAME) ^ names)[:3]}")
    table["IMAGE_PATH"] = table.NAME.map(lambda name: test_dir / "images" / name)
    table["MASK_PATH"] = table.NAME.map(masks)
    return table.sort_values("NAME").reset_index(drop=True)


def _patient_overlap(test, train_csv):
    if train_csv is None:
        return None
    train = pd.read_csv(train_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return sorted(set(test.PATIENT) & set(train.PATIENT.str.strip().str.upper()))


def _read_reference(path):
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Masque illisible : {path}")
    ref = raw > (0 if raw.max() <= 1 else 127)
    if not ref.any():
        raise ValueError(f"Masque de référence vide : {path}")
    return ref


def _save_overlay(path, image_path, ref, pred, title):
    image = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    rows, columns = np.nonzero(ref | pred)
    cy, cx = (rows.min() + rows.max()) / 2, (columns.min() + columns.max()) / 2
    half = max(rows.max() - rows.min(), columns.max() - columns.min(), 60) * 0.85
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), layout="constrained")
    for ax, zoom in zip(axes, (False, True)):
        ax.imshow(image)
        for mask, color in ((ref, REFERENCE_COLOR), (pred, PREDICTION_COLOR)):
            if mask.any():
                # Padding keeps contours closed when the mask touches the border.
                ax.contour(np.arange(-1, mask.shape[1] + 1), np.arange(-1, mask.shape[0] + 1),
                           np.pad(mask.astype(float), 1), levels=[.5], colors=color, linewidths=1.1)
        if zoom:
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
        else:
            ax.set_xlim(-.5, ref.shape[1] - .5)
            ax.set_ylim(ref.shape[0] - .5, -.5)
        ax.set_axis_off()
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _predict(test, model, imgsz, confidence, device, overlay_dir, mask_dir):
    rows, diameters = [], []
    for i, info in enumerate(test.itertuples(), 1):
        ref = _read_reference(info.MASK_PATH)
        result = model.predict(source=str(info.IMAGE_PATH), imgsz=imgsz, conf=confidence, device=device,
                               classes=[0], retina_masks=True, augment=False, save=False, verbose=False)[0]
        if tuple(result.orig_shape) != ref.shape:
            raise ValueError(f"Dimensions image/masque différentes : {info.NAME}")
        index, score, count, pred = select_prediction(result, ref.shape)
        if pred is None:
            if count:
                raise ValueError(f"Boîtes et masques incohérents : {info.NAME}")
            pred = np.zeros_like(ref)
        metrics = measure_masks(pred, ref)
        rows.append(dict(NAME=info.NAME, PATIENT=info.PATIENT, SIDE=info.SIDE, confidence=score,
                         n_predictions=count, missing_detection=count == 0, multiple_predictions=count > 1,
                         empty_selected_mask=count > 0 and not pred.any(), **metrics))

        box = None if index is None else result.boxes.xyxy[index].detach().cpu().numpy()
        _, _, ref_px = largest_component(ref)
        values, status, _, _ = measure_vertical_diameters(box, pred if pred.any() else None)
        for method, value in values.items():
            diameters.append(dict(NAME=info.NAME, PATIENT=info.PATIENT, method=method, status=status[method],
                                  reference_px=ref_px, diameter_px=value, error_px=value - ref_px,
                                  abs_error_px=abs(value - ref_px)))

        if not cv2.imwrite(str(mask_dir / f"{Path(info.NAME).stem}_pred.png"), pred.astype(np.uint8) * 255):
            raise IOError(f"Échec de sauvegarde du masque : {info.NAME}")
        conf_text = "aucune détection" if count == 0 else f"conf {score:.3f}"
        _save_overlay(overlay_dir / f"{Path(info.NAME).stem}.png", info.IMAGE_PATH, ref, pred,
                      f"{info.NAME} · Dice {metrics['dice']:.3f} · {conf_text}")
        if i % 10 == 0 or i == len(test):
            print(f"{i}/{len(test)} images évaluées")
    return pd.DataFrame(rows), pd.DataFrame(diameters)


def _ultralytics_metrics(test, model, imgsz, device, output):
    """Mask mAP50-95, mAP50, precision and recall, as in the k-fold checkpoint metrics.

    YOLO labels are rebuilt from the PNG masks in a temporary copy of the test set, with the same
    polygon extraction as the training data; the test folder itself is left untouched.
    """
    with TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        dataset = Path(temp)
        (dataset / "images").mkdir()
        (dataset / "masks").mkdir()
        for info in test.itertuples():
            copy2(info.IMAGE_PATH, dataset / "images")
            copy2(info.MASK_PATH, dataset / "masks")
        pending, _ = prepare_labels(dataset)
        (dataset / "labels").mkdir()
        for label, polygon in pending.items():
            label.write_text(polygon, encoding="utf-8")
        descriptor = dataset / "test.yaml"
        descriptor.write_text(yaml.safe_dump(dict(path=str(dataset), train="images", val="images",
                                                  names={0: "optic_disc"})), encoding="utf-8")
        metrics = model.val(data=str(descriptor), split="val", imgsz=imgsz, device=device, batch=8, workers=0,
                            plots=False, verbose=False, project=str(output), name="ultralytics_val")
    return pd.DataFrame([dict(mask_mAP50_95=float(metrics.seg.map), mask_mAP50=float(metrics.seg.map50),
                              mask_precision=float(metrics.seg.mp), mask_recall=float(metrics.seg.mr))])


def _bootstrap(values, rng_seed, repeats):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(rng_seed)
    samples = rng.integers(len(values), size=(repeats, len(values)))
    return tuple(np.quantile(values[samples].mean(axis=1), [.025, .975]))


def _diameter_summary(diameters, seed, repeats):
    rows = []
    for method, group in diameters.groupby("method", sort=False):
        valid = group[group.status.eq("ok")]
        patients = valid.groupby("PATIENT")[["error_px", "abs_error_px"]].mean()
        low, high = _bootstrap(patients.abs_error_px, seed, repeats)
        rows.append(dict(method=method, n_images=len(group), n_valid_images=len(valid),
                         coverage=len(valid) / len(group), mae_px=patients.abs_error_px.mean(),
                         mae_ci95_low=low, mae_ci95_high=high, bias_px=patients.error_px.mean(),
                         median_abs_error_px=valid.abs_error_px.median(), max_abs_error_px=valid.abs_error_px.max()))
    return pd.DataFrame(rows)


def _confidence_curve(per_image, threshold):
    """Coverage and quality when images below a stricter confidence are rejected."""
    rows = []
    top = per_image.confidence.max()
    thresholds = np.round(np.arange(threshold, 1.0, 0.025), 3)
    for t in thresholds[thresholds <= top] if np.isfinite(top) else []:
        kept = per_image[per_image.confidence >= t]
        rows.append(dict(threshold=t, coverage=len(kept) / len(per_image), n_kept=len(kept),
                         dice_kept=kept.dice.mean() if len(kept) else np.nan,
                         min_dice_kept=kept.dice.min() if len(kept) else np.nan))
    return pd.DataFrame(rows)


def _score_limits(*values):
    # Zoom on the observed range while keeping 1 as the visible ceiling.
    low = min(np.nanmin(v) for v in values if len(v))
    return max(-.03, low - .05), 1.01


def _strip(ax, groups, labels, colors, ylabel, title, zero_line=False, ylim=None):
    rng = np.random.default_rng(0)
    boxes = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=.45,
                       medianprops={"color": "#191919"})
    for x, (values, box, color) in enumerate(zip(groups, boxes["boxes"], colors), 1):
        box.set_facecolor(color)
        box.set_alpha(.18)
        ax.scatter(x + rng.uniform(-.13, .13, len(values)), values, s=18, color=color,
                   edgecolors="white", linewidths=.5, zorder=3)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    if zero_line:
        ax.axhline(0, color="#666666", lw=1, ls="--")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set(ylabel=ylabel, title=title)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)


def _figures(output, per_image, per_patient, diameters, curve):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
    panels = [("dice", 1, "Dice", True), ("iou", 1, "IoU", True),
              ("area_error_signed", 100, "Erreur de surface (%)", False),
              ("center_distance_normalized", 100, "Distance des centres (% du diamètre)", False)]
    for ax, (metric, factor, title, score) in zip(axes, panels):
        groups = [factor * per_image[metric].dropna().to_numpy(), factor * per_patient[metric].dropna().to_numpy()]
        _strip(ax, groups, ["Images", "Patients"], SERIES[:2], None, title, metric == "area_error_signed",
               _score_limits(*groups) if score else None)
    fig.savefig(output / "metric_distributions.png", dpi=150)
    plt.close(fig)

    detected = per_image.dropna(subset=["confidence"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    axes[0].scatter(detected.confidence, detected.dice, s=24, color=SERIES[0], edgecolors="white", linewidths=.5)
    for row in detected.nsmallest(3, "dice").itertuples():
        axes[0].annotate(Path(row.NAME).stem, (row.confidence, row.dice), textcoords="offset points",
                         xytext=(5, 3), fontsize=8, color="#666666")
    axes[0].set(xlabel="Confiance de la détection retenue", ylabel="Dice", title="Dice selon la confiance",
                ylim=_score_limits(per_image.dice.to_numpy()))
    axes[1].plot(curve.threshold, curve.dice_kept, color=SERIES[0], lw=2, label="Dice moyen")
    axes[1].plot(curve.threshold, curve.min_dice_kept, color=SERIES[1], lw=2, ls="--", label="Dice minimum")
    axes[1].set(xlabel="Seuil de rejet", ylabel="Dice des images conservées",
                title="Qualité des images conservées", ylim=_score_limits(per_image.dice.to_numpy()))
    axes[1].legend(fontsize=8)
    axes[2].plot(curve.threshold, 100 * curve.coverage, color=SERIES[0], lw=2)
    axes[2].set(xlabel="Seuil de rejet", ylabel="Images conservées (%)", title="Couverture", ylim=(0, 103))
    for ax in axes:
        ax.grid(alpha=.25)
        ax.set_axisbelow(True)
    fig.savefig(output / "confidence.png", dpi=150)
    plt.close(fig)

    valid = diameters[diameters.status.eq("ok")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    groups = [valid.loc[valid.method.eq(m), "error_px"].to_numpy() for m in METHODS]
    _strip(axes[0], groups, list(METHODS.values()), SERIES, "Erreur signée (px)",
           "Erreur du diamètre vertical", zero_line=True)
    for method, color in zip(METHODS, SERIES):
        part = valid[valid.method.eq(method)]
        axes[1].scatter(part.reference_px, part.diameter_px, s=18, color=color, label=METHODS[method],
                        edgecolors="white", linewidths=.5)
    low, high = valid[["reference_px", "diameter_px"]].min().min(), valid[["reference_px", "diameter_px"]].max().max()
    axes[1].plot([low, high], [low, high], color="#666666", lw=1, ls="--", label="Identité")
    axes[1].set(xlabel="Référence (px)", ylabel="Estimation (px)", title="Diamètre estimé et référence")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.25)
    fig.savefig(output / "diameter.png", dpi=150)
    plt.close(fig)


def benchmark_test(weights, test_dir, *, test_csv=None, train_csv=None, imgsz=None, confidence_threshold=0.25,
                   device=None, bootstrap_seed=42, bootstrap_repeats=10000, gallery_count=6):
    """Run the final model on the test set, export tables and figures, and write report.html."""
    weights, test_dir = Path(weights).resolve(), Path(test_dir).resolve()
    test = _read_test_set(test_dir, None if test_csv is None else Path(test_csv))
    overlap = _patient_overlap(test, train_csv)
    model = YOLO(str(weights))
    if model.task != "segment":
        raise ValueError(f"Checkpoint de segmentation attendu : {weights}")
    if imgsz is None:
        imgsz = (getattr(model, "overrides", {}) or {}).get("imgsz", 512)
    device = (0 if torch.cuda.is_available() else "cpu") if device is None else device

    experiment = weights.parents[1].name if weights.parent.name == "weights" else weights.stem
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = ROOT / "runs" / "benchmarks" / f"test_{experiment}_{stamp}"
    overlay_dir, mask_dir = output / "overlays", output / "predicted_masks"
    overlay_dir.mkdir(parents=True)
    mask_dir.mkdir()

    per_image, diameters = _predict(test, model, imgsz, confidence_threshold, device, overlay_dir, mask_dir)
    ultralytics_metrics = _ultralytics_metrics(test, model, imgsz, device, output)
    # summarize() groups by fold; the whole test set forms a single group.
    per_patient, global_summary, _, failures, _ = summarize(per_image.assign(fold="test"),
                                                            bootstrap_seed, bootstrap_repeats)
    per_patient = per_patient.drop(columns="fold")
    failures = failures.drop(columns="fold")
    diameter_summary = _diameter_summary(diameters, bootstrap_seed, bootstrap_repeats)
    curve = _confidence_curve(per_image, confidence_threshold)
    _figures(output, per_image, per_patient, diameters, curve)

    for name, table in [("per_image", per_image), ("per_patient", per_patient), ("global_summary", global_summary),
                        ("failures", failures), ("diameters", diameters), ("diameter_summary", diameter_summary),
                        ("confidence_curve", curve), ("ultralytics_metrics", ultralytics_metrics),
                        ("test_set", test.assign(IMAGE_PATH=test.IMAGE_PATH.map(str), MASK_PATH=test.MASK_PATH.map(str)))]:
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")

    detected = per_image.dropna(subset=["confidence"])
    versions = {name: importlib.metadata.version(name) for name in
                ["ultralytics", "torch", "numpy", "pandas", "opencv-python", "matplotlib"]}
    manifest = dict(experiment=experiment, weights=str(weights), test_dir=str(test_dir),
                    test_csv=None if test_csv is None else str(test_csv), patients_known=test_csv is not None,
                    train_csv=None if train_csv is None else str(train_csv), patient_overlap_with_train=overlap,
                    created_utc=stamp, imgsz=imgsz, confidence=confidence_threshold, device=str(device),
                    retina_masks=True, gallery_count=gallery_count,
                    selection="highest confidence among class 0 predictions; no morphological postprocessing",
                    missing="Dice/IoU=0, signed area error=-1, center unavailable",
                    primary_aggregation="mean of per-patient means",
                    ultralytics_metrics="model.val on YOLO polygons rebuilt from the test masks, default val conf",
                    # Spearman = Pearson on ranks; avoids pandas' scipy dependency.
                    confidence_dice_spearman=(float(detected.confidence.rank().corr(detected.dice.rank()))
                                              if len(detected) > 2 else None),
                    bootstrap=dict(seed=bootstrap_seed, repeats=bootstrap_repeats, unit="patient",
                                   method="percentile"),
                    versions=versions, python=platform.python_version())
    (output / "test_config.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = write_test_report(output)
    print("Résultats sauvegardés :", output)
    return report
