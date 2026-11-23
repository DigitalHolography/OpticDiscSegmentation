import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import yaml

from .dataset import prepare_labels
from .paths import ROOT


def image_list(table, root):
    return "".join((root / p).resolve().as_posix() + "\n" for p in table.IMAGE_PATH)


def descriptor(folder):
    return yaml.safe_dump(dict(path=folder.resolve().as_posix(), train="train.txt", val="val.txt", names={0: "optic_disc"}))


def publish(files):
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as stream:
            stream.write(content)
        Path(stream.name).replace(path)


def rematerialize(folds_dir, root=ROOT):
    """Rebuild machine-local YOLO paths from previously prepared CSV partitions."""
    pending = {}
    for folder in sorted(folds_dir.glob("fold_*")):
        for split, filename in (("train", "train.csv"), ("val", "valid.csv")):
            table = pd.read_csv(folder / filename, dtype=str, keep_default_na=False)
            if not all((root / path).is_file() for path in table.IMAGE_PATH):
                raise FileNotFoundError(f"Images introuvables pour {folder}")
            pending[folder / (split + ".txt")] = image_list(table, root)
        pending[folder / "dataset.yaml"] = descriptor(folder)
    if not pending:
        raise ValueError("Aucun fold préparé.")
    publish(pending)


def features(rows):
    # Count per image, independently for each available metadata column.
    return Counter((column, row.get(column, '').strip().lower() or '<unspecified>')
                   for row in rows for column in ('PATHO', 'ANNOTATION_STATUS', 'SIDE'))


def assign_folds(groups, n_folds, seed, trials):
    by_size = {size: sorted(p for p, rows in groups.items() if len(rows) == size)
               for size in (1, 2)}
    slots = [{1: 0, 2: 0} for _ in range(n_folds)]
    for size in (2, 1):
        for _ in by_size[size]:
            fold = min(range(n_folds), key=lambda f: (
                2 * slots[f][2] + slots[f][1], slots[f][2] + slots[f][1], f))
            slots[fold][size] += 1
    vectors = {p: features(rows) for p, rows in groups.items()}
    totals = features([row for rows in groups.values() for row in rows])
    image_total = sum(map(len, groups.values()))
    rng = random.Random(seed)
    best, best_score = None, float('inf')
    for _ in range(trials):
        candidate = [[] for _ in range(n_folds)]
        for size in (2, 1):
            patients = by_size[size].copy()
            rng.shuffle(patients)
            offset = 0
            for f in range(n_folds):
                count = slots[f][size]
                candidate[f].extend(patients[offset:offset + count])
                offset += count
        score = 0.0
        for patients in candidate:
            observed = Counter()
            for patient in patients:
                observed.update(vectors[patient])
            image_count = sum(len(groups[p]) for p in patients)
            for key, total in totals.items():
                expected = total * image_count / image_total
                score += (observed[key] - expected) ** 2 / max(expected, 1.0)
        if score < best_score:
            best, best_score = candidate, score
    return {patient: f + 1 for f, patients in enumerate(best) for patient in patients}, best_score


def prepare_folds(dataset, source, n_folds=5, seed=42, trials=2000, *, root=ROOT):
    dataset = Path(dataset).resolve()
    output = dataset / "folds"
    image_dir = dataset / "images"
    if any(p.is_dir() and p.name not in {f"fold_{i}" for i in range(1, n_folds+1)} for p in output.glob("fold_*")):
        raise ValueError("Nombre de folds différent de la partition existante.")
    if n_folds < 2 or trials < 1:
        raise ValueError("Require at least two folds and one candidate partition.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not {"PATIENT", "NAME", "SIDE", "Matthis CHECK"}.issubset(fields):
            raise ValueError("CSV requires PATIENT, NAME, SIDE and Matthis CHECK.")
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate CSV column names.")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no images.")

    groups = defaultdict(list)
    seen_names, seen_eyes = set(), set()
    for line, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Line {line}: malformed CSV row.")
        patient, side = row["PATIENT"].strip().upper(), row["SIDE"].strip().upper()
        name = row["NAME"].strip()
        if not patient or side not in {"L", "R"}:
            raise ValueError(f"Line {line}: invalid patient or eye side.")
        if row["Matthis CHECK"].strip().lower() != "done":
            raise ValueError(f"Line {line}: only reviewed done images are allowed.")
        if not name or name in {".", ".."} or any(c in name for c in ("/", chr(92), ":")):
            raise ValueError(f"Line {line}: invalid image filename.")
        if name.casefold() in seen_names or (patient, side) in seen_eyes:
            raise ValueError(f"Line {line}: duplicate image or patient eye.")
        seen_names.add(name.casefold())
        seen_eyes.add((patient, side))
        row.update(PATIENT=patient, SIDE=side, NAME=name)
        groups[patient].append(row)
    if len(groups) < n_folds:
        raise ValueError("Fewer patients than folds.")
    all_names = {row["NAME"].strip() for row in rows}
    actual_images = {p.name for p in (dataset / "images").iterdir() if p.is_file()}
    if actual_images != all_names:
        raise ValueError("The images directory and CSV must contain exactly the same images.")

    pending, diagnostic = prepare_labels(dataset)
    assignments, _ = assign_folds(groups, n_folds, seed, trials)
    all_patients = set(groups)
    validation_seen = set()
    summary = []
    by_name = {r["NAME"]: r for r in rows}
    for fold in range(1, n_folds + 1):
        val_patients = {p for p, assigned in assignments.items() if assigned == fold}
        train_patients = all_patients - val_patients
        train_names = {r["NAME"].strip() for p in train_patients for r in groups[p]}
        val_names = {r["NAME"].strip() for p in val_patients for r in groups[p]}
        if not val_names or train_patients & val_patients:
            raise RuntimeError("Empty validation fold or patient leakage.")
        if train_names & val_names or train_names | val_names != all_names:
            raise RuntimeError("Invalid image partition.")
        if validation_seen & val_names:
            raise RuntimeError("An image occurs in multiple validation folds.")
        validation_seen.update(val_names)
        folder = output / f"fold_{fold}"
        summary.append(dict(fold=fold, train_images=len(train_names), val_images=len(val_names), train_patients=len(train_patients), val_patients=len(val_patients)))
        for split, names, csv_name in (("train", train_names, "train.csv"),
                                        ("val", val_names, "valid.csv")):

            manifest = pd.DataFrame([by_name[name] for name in sorted(names)])
            manifest["FOLD"] = manifest.PATIENT.map(assignments)
            manifest["IMAGE_PATH"] = [(image_dir / name).relative_to(root).as_posix() for name in manifest.NAME]
            manifest["MASK_PATH"] = [(dataset / "masks" / (Path(name).stem + "_mask.png")).relative_to(root).as_posix() for name in manifest.NAME]
            csv_path = folder / csv_name
            if csv_path.exists():
                old = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
                keys = ["NAME", "PATIENT", "SIDE"]
                if not old[keys].sort_values("NAME").reset_index(drop=True).equals(manifest[keys].reset_index(drop=True)):
                    raise ValueError(f"Partition CSV existante différente : {csv_path}")
            pending[csv_path] = manifest.to_csv(index=False)
            txt_path = folder / (split + ".txt")
            if txt_path.exists():
                previous = txt_path.read_text(encoding="utf-8-sig").splitlines()
                if sorted(Path(p).name for p in previous) != sorted(names):
                    raise ValueError(f"Partition TXT existante différente : {txt_path}")
            pending[txt_path] = image_list(manifest, root)
        pending[folder / "dataset.yaml"] = descriptor(folder)
    if validation_seen != all_names:
        raise ValueError("Couverture de validation incomplète.")
    stats = pd.DataFrame(summary)
    pending[output / "partitions.csv"] = stats.to_csv(index=False)
    pending[output / "polygon_png_consistency.csv"] = diagnostic.to_csv(index=False)
    publish(pending)
    return stats, diagnostic.loc[diagnostic.polygon_png_iou < 0.98]
