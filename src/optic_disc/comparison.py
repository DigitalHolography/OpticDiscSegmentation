from pathlib import Path

import numpy as np
import pandas as pd

from .plotting import comparison_figures
from .report import write_comparison_report

METRICS = {"dice": "Dice", "iou": "IoU"}


def load_scores(path, key, identity):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [*identity, *METRICS]
    if not set(required).issubset(frame):
        raise ValueError(f"Colonnes manquantes dans {path}")
    frame = frame[required].apply(lambda column: column.str.strip())
    if frame.empty or frame[identity].eq("").any().any() or frame[key].duplicated().any():
        raise ValueError(f"Identifiants vides ou dupliqués dans {path}")
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="raise")
        if not frame[metric].between(0, 1).all():
            raise ValueError(f"Score {metric} hors de [0, 1] dans {path}")
    return frame.set_index(key).sort_index()


def compare_benchmarks(experiments, reference, output, levels=("patient",)):
    names = [name for name, _ in experiments]
    if len(names) < 2 or len(names) != len(set(names)) or reference not in names:
        raise ValueError("Utiliser des noms uniques et indiquer une référence dans experiments.")
    if not levels or not set(levels) <= {"image", "patient"}:
        raise ValueError("levels doit contenir patient et/ou image.")

    scores = {"image": {}, "patient": {}}
    for name, directory in experiments:
        folder = Path(directory)
        images = load_scores(folder / "per_image.csv", "NAME", ["NAME", "PATIENT", "SIDE", "fold"])
        patients = load_scores(folder / "per_patient.csv", "PATIENT", ["PATIENT", "fold", "n_images"])
        grouped = images.groupby("PATIENT")
        if (not grouped.size().index.equals(patients.index)
                or not grouped.size().equals(patients.n_images.astype(int))
                or not grouped.fold.nunique().eq(1).all()
                or not grouped.fold.first().equals(patients.fold)
                or not np.allclose(grouped[list(METRICS)].mean(), patients[list(METRICS)], atol=1e-9, rtol=0)):
            raise ValueError(f"Les exports image et patient divergent pour {name}.")
        scores["image"][name] = images
        scores["patient"][name] = patients

    for level, columns in {"image": ["PATIENT", "SIDE", "fold"], "patient": ["fold", "n_images"]}.items():
        identities = scores[level][reference][columns]
        for name, frame in scores[level].items():
            if not frame[columns].equals(identities):
                raise ValueError(f"{name} et {reference} diffèrent au niveau {level} (identifiants, vues ou folds).")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables, deltas = {}, {}
    for level in levels:
        rows = []
        for name in names:
            for metric, label in METRICS.items():
                values = 100 * scores[level][name][metric]
                rows.append({
                    "Expérience": name, "Métrique": label, "Effectif": len(values),
                    "Moyenne": values.mean(), "Écart-type": values.std(ddof=1),
                    "Médiane": values.median(), "Minimum": values.min(), "Maximum": values.max(),
                })
        tables[level] = pd.DataFrame(rows)
        tables[level].to_csv(output / f"summary_{level}.csv", index=False)

    for level in levels:
        baseline = scores[level][reference][list(METRICS)]
        deltas[level] = {name: scores[level][name][list(METRICS)] - baseline for name in names if name != reference}
        pd.concat(deltas[level], names=["experiment"]).to_csv(output / f"paired_differences_{level}.csv")
    comparison_figures(scores, deltas, names, reference, levels, METRICS, output)
    write_comparison_report(output, reference=reference, levels=levels)
    return tables
