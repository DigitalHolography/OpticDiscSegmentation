import json
from itertools import combinations
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from .diameter import METHODS, largest_component, measure_vertical_diameters
from .diameter_report import save_diameter_figure, save_overlay, write_diameter_report
from .metrics import overlap_scores
from .paths import ROOT
from .predictions import select_prediction


IDENTITY = ["NAME", "PATIENT", "SIDE"]
ERRORS = ["abs_error_px", "error_px", "abs_scale_error_um_per_px", "scale_error_um_per_px"]


def _read_split(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(IDENTITY) <= set(frame) or frame.empty:
        raise ValueError(f"Partition vide ou colonnes d'identité manquantes : {path}")
    frame[IDENTITY] = frame[IDENTITY].apply(lambda column: column.str.strip())
    frame["PATIENT"] = frame.PATIENT.str.upper()
    frame["SIDE"] = frame.SIDE.str.upper()
    if (frame[IDENTITY].eq("").any().any() or frame.NAME.str.casefold().duplicated().any()
            or frame.duplicated(["PATIENT", "SIDE"]).any()):
        raise ValueError(f"Identifiants vides ou en double : {path}")
    return frame.set_index("NAME", drop=False).sort_index()


def _read_partitions(folder):
    overview = pd.read_csv(folder / "partitions.csv", dtype=str, keep_default_na=False)
    if "fold" not in overview or not overview.fold.str.fullmatch(r"[1-9]\d*").all():
        raise ValueError(f"Numéros de folds invalides : {folder}")
    folds = sorted(overview.fold.astype(int))
    if len(folds) < 2 or len(set(folds)) != len(folds):
        raise ValueError(f"Au moins deux folds distincts sont requis : {folder}")

    training, validation = {}, {}
    for fold in folds:
        fold_dir = folder / f"fold_{fold}"
        training[fold] = _read_split(fold_dir / "train.csv")
        validation[fold] = _read_split(fold_dir / "valid.csv")
        if "FOLD" in validation[fold] and not validation[fold].FOLD.eq(str(fold)).all():
            raise ValueError(f"Affectations de validation incohérentes : {fold_dir}")

    cohort = pd.concat(validation.values()).sort_index()
    if cohort.NAME.str.casefold().duplicated().any():
        raise ValueError(f"Une image appartient à plusieurs folds de validation : {folder}")
    seen = set()
    for fold in folds:
        held_out = validation[fold]
        patients = set(held_out.PATIENT)
        if patients & seen or patients & set(training[fold].PATIENT):
            raise ValueError(f"Un patient est présent dans plusieurs partitions : {folder}, fold {fold}")
        seen.update(patients)
        expected = cohort.drop(index=held_out.index)
        if not expected[IDENTITY].equals(training[fold][IDENTITY]):
            raise ValueError(f"Le train diffère du complément de la validation : {folder}, fold {fold}")
    return training, validation


def _verify_run(run_dir, partitions, folds_dir, declared_folds):
    training, validation = partitions
    checkpoints = {fold: run_dir / f"fold_{fold}" / "weights" / "best.pt" for fold in validation}
    actual_checkpoints = set(run_dir.glob("fold_*/weights/best.pt"))
    if actual_checkpoints != set(checkpoints.values()):
        raise ValueError(f"Les checkpoints de {run_dir} ne correspondent pas aux folds {list(validation)}.")

    recorded_folds = set()
    environment = run_dir / "environment.json"
    if environment.is_file():
        recorded = json.loads(environment.read_text(encoding="utf-8-sig")).get("folds_dir")
        if recorded and (ROOT / recorded).is_dir():
            recorded_folds.add((ROOT / recorded).resolve())
    for fold, checkpoint in checkpoints.items():
        args = checkpoint.parents[1] / "args.yaml"
        if not args.is_file():
            continue
        data = (yaml.safe_load(args.read_text(encoding="utf-8-sig")) or {}).get("data")
        if not isinstance(data, str):
            continue
        parent = PureWindowsPath(data).parent.name
        if parent.startswith("fold_") and parent != f"fold_{fold}":
            raise ValueError(f"Fold d'entraînement incohérent dans {args} : {data}")
        data_path = ROOT / data
        if data_path.is_file() and parent == f"fold_{fold}":
            recorded_folds.add(data_path.resolve().parents[1])

    folders = recorded_folds.copy()
    if declared_folds is not None:
        folders.add(Path(declared_folds).resolve())
    if not folders:
        raise ValueError(f"Folds d'origine introuvables pour {run_dir}. Renseigner run_folds pour ce run.")
    for folder in sorted(folders):
        other_training, other_validation = partitions if folder == folds_dir else _read_partitions(folder)
        if set(other_validation) != set(validation):
            raise ValueError(f"Les numéros de folds diffèrent pour {run_dir} et {folds_dir}.")
        for fold in validation:
            if (not validation[fold][IDENTITY].equals(other_validation[fold][IDENTITY])
                    or not training[fold][IDENTITY].equals(other_training[fold][IDENTITY])):
                raise ValueError(f"Partitions différentes pour {run_dir}, fold {fold} : {folder} et {folds_dir}")
    provenance = dict(recorded_folds=[str(folder) for folder in sorted(recorded_folds)],
                      declared_folds=str(Path(declared_folds).resolve()) if declared_folds is not None else None)
    return checkpoints, provenance


def _asset_path(value, dataset, kind):
    relative = Path(value)
    path = ROOT / relative
    # Keep portable folds usable if the parent data folder was renamed after preparation.
    if not path.is_file() and relative.parent.name == kind:
        path = dataset / kind / relative.name
    if not value or not path.is_file():
        raise FileNotFoundError(f"Fichier {kind} introuvable : {value}")
    return path


def _validation_images(validation, dataset):
    for fold, frame in validation.items():
        if not {"IMAGE_PATH", "MASK_PATH"} <= set(frame):
            raise ValueError(f"IMAGE_PATH et MASK_PATH sont requis dans la validation du fold {fold}.")
        for row in frame.itertuples(index=False):
            image = _asset_path(row.IMAGE_PATH, dataset, "images")
            mask = _asset_path(row.MASK_PATH, dataset, "masks")
            if image.name != row.NAME:
                raise ValueError(f"Nom d'image incohérent dans le fold {fold} : {row.NAME}")
            yield fold, row, image, mask


def _inference(validation, checkpoints, dataset, *, imgsz, device, confidence, reference_diameter_um):
    current_fold = None
    models = {}
    for fold, row, image, mask_path in _validation_images(validation, dataset):
        if fold != current_fold:
            models.clear()
            for name, run in checkpoints.items():
                models[name] = YOLO(str(run[fold]))
                if models[name].task != "segment":
                    raise ValueError(f"Checkpoint de segmentation attendu : {run[fold]}")
            current_fold = fold
            print(f"Validation du fold {fold} ({len(validation[fold])} images)")

        raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Masque de référence illisible : {mask_path}")
        ref, ref_contour, ref_px = largest_component(raw > (0 if raw.max() <= 1 else 127))
        if ref is None or ref_px <= 0:
            raise ValueError(f"Masque de référence vide ou de hauteur nulle : {mask_path}")
        ref_scale = reference_diameter_um / ref_px
        rows = []
        overlays = {}
        for name, model in models.items():
            result = model.predict(source=str(image), imgsz=imgsz, device=device, conf=confidence,
                                   classes=[0], retina_masks=True, augment=False, save=False, verbose=False)[0]
            if tuple(result.orig_shape) != ref.shape:
                raise ValueError(f"Dimensions de l'image et du masque de référence différentes : {row.NAME}")
            index, score, count, pred = select_prediction(result, ref.shape)
            box = None if index is None else result.boxes.xyxy[index].detach().cpu().numpy()
            diameters, status, contour, ellipse = measure_vertical_diameters(box, pred)
            overlays[name] = dict(box=box if status["bbox"] == "ok" else None, contour=contour,
                                  ellipse=ellipse, diameters=diameters)
            ellipse_dice = ellipse_iou = np.nan
            if ellipse is not None:
                raster = cv2.ellipse(np.zeros_like(ref), ellipse, 1, thickness=cv2.FILLED)
                ellipse_dice, ellipse_iou = overlap_scores(raster.astype(bool), ref.astype(bool))

            for method, diameter in diameters.items():
                error = diameter - ref_px
                scale = reference_diameter_um / diameter
                scale_error = scale - ref_scale
                rows.append(dict(NAME=row.NAME, PATIENT=row.PATIENT, SIDE=row.SIDE, fold=fold,
                                 run=name, method=method, status=status[method], confidence=score,
                                 n_predictions=count, reference_px=ref_px, diameter_px=diameter,
                                 error_px=error, abs_error_px=abs(error), reference_scale_um_per_px=ref_scale,
                                 scale_um_per_px=scale, scale_error_um_per_px=scale_error,
                                 abs_scale_error_um_per_px=abs(scale_error),
                                 scale_error_pct=100 * scale_error / ref_scale,
                                 ellipse_dice=ellipse_dice if method == "ellipse" else np.nan,
                                 ellipse_iou=ellipse_iou if method == "ellipse" else np.nan))
        yield rows, image, ref_contour, ref_px, overlays


def _patient_values(images):
    return images.groupby("PATIENT", sort=True)[ERRORS].mean().dropna(subset=["abs_error_px"])


def _bootstrap(values, seed, repeats):
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repeats, 512):
        count = min(512, repeats - start)
        samples = rng.integers(len(values), size=(count, len(values)))
        means.append(values[samples].mean(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975])


def _statistics(images, seed, repeats):
    groups = dict(tuple(images.groupby(["run", "method"], sort=False)))
    common = set(images.NAME) - set(images.loc[images.status.ne("ok"), "NAME"])
    summaries, patients, comparisons = [], [], []
    for (run, method), group in groups.items():
        for cohort, eligible in [("available", group), ("common", group[group.NAME.isin(common)])]:
            scores = _patient_values(eligible)
            valid = eligible.status.eq("ok")
            low, high = _bootstrap(scores.abs_error_px.to_numpy(), seed, repeats)
            bias_low, bias_high = _bootstrap(scores.error_px.to_numpy(), seed, repeats)
            summaries.append(dict(run=run, method=method, cohort=cohort, n_images=len(eligible),
                                  n_patients=eligible.PATIENT.nunique(), n_valid_images=int(valid.sum()),
                                  n_valid_patients=len(scores), coverage=float(valid.mean()),
                                  mae_px=scores.abs_error_px.mean(), mae_ci95_low=low, mae_ci95_high=high,
                                  bias_px=scores.error_px.mean(), bias_ci95_low=bias_low, bias_ci95_high=bias_high,
                                  scale_mae_um_per_px=scores.abs_scale_error_um_per_px.mean(),
                                  scale_bias_um_per_px=scores.scale_error_um_per_px.mean()))
            patients.append(scores.reset_index().assign(run=run, method=method, cohort=cohort))

    for (first, left), (second, right) in combinations(groups.items(), 2):
        matched = left.merge(right, on=["NAME", "PATIENT"], suffixes=("_a", "_b"), validate="one_to_one")
        matched = matched.dropna(subset=["abs_error_px_a", "abs_error_px_b"])
        delta = (matched.abs_error_px_b - matched.abs_error_px_a).groupby(matched.PATIENT).mean()
        low, high = _bootstrap(delta.to_numpy(), seed, repeats)
        comparisons.append(dict(run_a=first[0], method_a=first[1], run_b=second[0], method_b=second[1],
                                n_common_images=len(matched), n_common_patients=len(delta),
                                mae_delta_b_minus_a_px=delta.mean(), ci95_low=low, ci95_high=high))
    return pd.DataFrame(summaries), pd.concat(patients, ignore_index=True), pd.DataFrame(comparisons)


def compare_vertical_diameters(runs, folds_dir, output, *, run_folds=None, imgsz=512, device=None,
                               confidence=0.25, reference_diameter_um=1921.0, bootstrap_seed=42,
                               bootstrap_repeats=10000, gallery_count=6):
    """Evaluate three native-pixel diameter estimates for each of two segmentation runs."""
    runs = {name: Path(path).resolve() for name, path in runs.items()}
    if len(runs) != 2 or len(set(runs.values())) != 2 or any(not name.strip() for name in runs):
        raise ValueError("Deux runs distincts et nommés sont requis.")
    run_folds = {} if run_folds is None else run_folds
    if set(run_folds) - set(runs):
        raise ValueError("Les noms de run_folds doivent correspondre à ceux de runs.")
    if not 0 < confidence <= 1 or not np.isfinite(reference_diameter_um) or reference_diameter_um <= 0:
        raise ValueError("Le seuil de confiance et le diamètre physique doivent être valides.")
    if bootstrap_repeats < 1 or gallery_count < 0:
        raise ValueError("Prévoir au moins un tirage bootstrap et un nombre de superpositions positif ou nul.")

    folds_dir, output = Path(folds_dir).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choisir un nouveau dossier de résultats : {output}")
    partitions = _read_partitions(folds_dir)
    _, validation = partitions
    verified = {name: _verify_run(path, partitions, folds_dir, run_folds.get(name)) for name, path in runs.items()}
    checkpoints = {name: paths for name, (paths, _) in verified.items()}
    list(_validation_images(validation, folds_dir.parent))
    device = (0 if torch.cuda.is_available() else "cpu") if device is None else device
    output.mkdir(parents=True, exist_ok=False)
    config = dict(folds_dir=str(folds_dir), runs={name: str(path) for name, path in runs.items()},
                  provenance={name: provenance for name, (_, provenance) in verified.items()},
                  checkpoints={name: {fold: str(path) for fold, path in paths.items()}
                               for name, paths in checkpoints.items()},
                  imgsz=imgsz, confidence=confidence, device=str(device), reference_diameter_um=reference_diameter_um,
                  bootstrap_seed=bootstrap_seed, bootstrap_repeats=bootstrap_repeats)
    (output / "diameter_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    records = []
    # Select evenly spaced examples in validation order to cover the folds without ranking on error.
    total = sum(len(frame) for frame in validation.values())
    examples = set(np.linspace(0, total - 1, min(gallery_count, total), dtype=int))
    predictions = _inference(validation, checkpoints, folds_dir.parent, imgsz=imgsz, device=device,
                             confidence=confidence, reference_diameter_um=reference_diameter_um)
    for i, (rows, image, contour, ref_px, overlays) in enumerate(predictions):
        records.extend(rows)
        if i in examples:
            save_overlay(output / f"overlay_{i + 1:03d}.png", image, contour, ref_px, overlays)

    images = pd.DataFrame(records)
    summary, patients, paired = _statistics(images, bootstrap_seed, bootstrap_repeats)
    failures = images.groupby(["run", "method", "fold", "status"], as_index=False).size()
    for name, frame in [("per_image", images), ("per_patient", patients), ("summary", summary),
                        ("paired_differences", paired), ("status_by_fold", failures)]:
        frame.to_csv(output / f"{name}.csv", encoding="utf-8-sig", index=False)
    save_diameter_figure(summary, output / "diameter_comparison.png")
    return write_diameter_report(output)
