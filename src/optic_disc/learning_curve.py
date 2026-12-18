"""Learning curve par validation croisée, sur les folds patient de `folds.prepare_folds`.

Pour chaque fold, la validation reste fixe et le train est réduit à des sous-ensembles emboîtés de
patients. Chaque point de la courbe correspond donc à K entraînements, un par fold.

Par défaut, les images d'un sous-ensemble sont répétées dans train.txt jusqu'à la taille du train complet :
à époques égales, tous les modèles font le même nombre d'itérations, et seul change le nombre d'images uniques.
"""
import gc
import json
import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.colors import to_rgb
from matplotlib.ticker import NullLocator
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from .folds import descriptor, image_list, publish
from .metrics import measure_masks
from .paths import ROOT
from .predictions import select_prediction
from .test_benchmark import SERIES, _read_reference
from .training import NoValidationSegmentationTrainer

# Libellé, couleur et marqueur propres à chaque métrique, quel que soit le choix affiché.
METRICS = {
    "dice": ("Dice", "#257de0", "o"),
    "iou": ("IoU", "#f47230", "s"),
    "mAP50_95": ("mAP50–95 des masques", "#00b894", "^"),
    "mAP50": ("mAP50 des masques", "#f2a600", "D"),
}


def patient_points(start, end, num):
    """Tailles entières croissantes, espacées géométriquement, en nombre de patients."""
    return np.unique(np.rint(np.geomspace(start, end, num)).astype(int)).tolist()


def read_folds(folds_dir):
    """Renvoie {fold: (train, validation)} depuis les CSV préparés."""
    folds_dir = Path(folds_dir)
    folds = {}
    for fold in pd.read_csv(folds_dir / "partitions.csv").fold:
        train_table, val_table = (pd.read_csv(folds_dir / f"fold_{fold}" / name, dtype=str, keep_default_na=False)
                                  for name in ("train.csv", "valid.csv"))
        if set(train_table.PATIENT) & set(val_table.PATIENT):
            raise ValueError(f"Fold {fold} : patients communs au train et à la validation.")
        folds[int(fold)] = train_table, val_table
    return folds


def nested_subsets(train_table, points, seed):
    """Sous-ensembles emboîtés : les patients d'un point sont tous repris aux points suivants."""
    patients = np.random.default_rng(seed).permutation(sorted(train_table.PATIENT.unique()))
    return {n: train_table[train_table.PATIENT.isin(patients[:n])].reset_index(drop=True) for n in points}


def repeat_images(table, n_rows):
    """Répète les images à parts égales (à une près) jusqu'à n_rows lignes."""
    return table.iloc[np.arange(n_rows) % len(table)].reset_index(drop=True)


@contextmanager
def _quiet(enabled):
    level = LOGGER.level
    if enabled:
        LOGGER.setLevel(logging.WARNING)
    try:
        yield
    finally:
        LOGGER.setLevel(level)


def _print_progress(trainer):
    """Affiche une ligne environ tous les 10 % des époques, même quand les logs Ultralytics sont masqués."""
    epoch, total = trainer.epoch + 1, trainer.epochs
    if epoch == 1 or epoch == total or epoch % max(1, total // 10) == 0:
        elapsed = (time.time() - trainer.train_time_start) / 60
        losses = " · ".join(f"{name} {float(value):.3f}" for name, value in trainer.tloss.items())
        print(f"    époque {epoch}/{total} · {elapsed:.1f} min, reste ~{elapsed / epoch * (total - epoch):.1f} min · "
              f"{losses}", flush=True)


def _free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test(weights, dataset_yaml, table, split, *, imgsz=512, confidence=0.25, device=0, batch=8, workers=0):
    """Évalue un checkpoint sur `table`, qui doit contenir les images de `split` dans le descripteur.

    Dice et IoU sont calculés contre les masques PNG puis moyennés par patient ; une image sans
    détection compte pour 0. Renvoie (métriques, tableau par image).
    """
    model = YOLO(str(weights))
    rows = []
    for info in table.itertuples():
        ref = _read_reference(ROOT / info.MASK_PATH)
        result = model.predict(source=str(ROOT / info.IMAGE_PATH), imgsz=imgsz, conf=confidence, device=device,
                               classes=[0], retina_masks=True, augment=False, save=False, verbose=False)[0]
        _, score, count, pred = select_prediction(result, ref.shape)
        if pred is None:
            if count:
                raise ValueError(f"Boîtes et masques incohérents : {info.NAME}")
            pred = np.zeros_like(ref)
        rows.append(dict(NAME=info.NAME, PATIENT=info.PATIENT, split=split, confidence=score,
                         missing_detection=count == 0, **measure_masks(pred, ref)))
    per_image = pd.DataFrame(rows)
    per_patient = per_image.groupby("PATIENT")[["dice", "iou"]].mean()
    segmentation = model.val(data=str(dataset_yaml), split=split, imgsz=imgsz, device=device, batch=batch,
                             workers=workers, plots=False, verbose=False,
                             project=str(Path(dataset_yaml).parent), name=f"eval_{split}", exist_ok=True).seg
    metrics = dict(dice=float(per_patient.dice.mean()), iou=float(per_patient.iou.mean()),
                   mAP50_95=float(segmentation.map), mAP50=float(segmentation.map50),
                   missing_rate=float(per_image.missing_detection.mean()))
    del model
    _free_memory()
    return metrics, per_image


def train(initial_weights, config, dataset_yaml, train_table, *, eval_yaml=None, confidence=0.25,
          device=0, batch=8, workers=0, cache=False, amp=True):
    """Entraîne depuis les poids initiaux, sans jamais consulter la validation.

    Renvoie (last.pt, métriques, tableau par image). Les métriques sont celles de `test` mesurées sur
    les images d'entraînement, complétées par les pertes de la dernière époque et la durée. `eval_yaml`
    désigne le descripteur sans répétition, si celui de l'entraînement répète des images.
    """
    folder = Path(dataset_yaml).parent
    settings = yaml.safe_load(Path(config).read_text(encoding="utf8"))
    started = time.perf_counter()
    model = YOLO(str(initial_weights))
    model.add_callback("on_train_epoch_end", _print_progress)
    model.train(data=str(dataset_yaml), cfg=str(config), device=device, batch=batch,
                workers=workers, cache=cache, amp=amp, val=False, plots=False,
                trainer=NoValidationSegmentationTrainer, project=str(folder), name="train", exist_ok=True)
    minutes = (time.perf_counter() - started) / 60
    weights = Path(model.trainer.last)
    del model
    _free_memory()

    history = pd.read_csv(folder / "train" / "results.csv")
    history.columns = history.columns.str.strip()
    last = history.iloc[-1]
    metrics, per_image = test(weights, eval_yaml or dataset_yaml, train_table, "train", imgsz=settings.get("imgsz", 512),
                              confidence=confidence, device=device, batch=batch, workers=workers)
    metrics.update(box_loss=float(last["train/box_loss"]), seg_loss=float(last["train/seg_loss"]),
                   cls_loss=float(last["train/cls_loss"]), epochs=len(history), minutes=minutes)
    return weights, metrics, per_image


def learning_curve_cv(folds_dir, config, initial_weights, run_dir, points, *, seed=42, repeat=True,
                      confidence=0.25, device=0, batch=8, workers=0, cache=False, amp=True, quiet=True):
    """Entraîne et évalue un modèle par fold et par taille ; `points` est en nombre de patients.

    repeat=True répète les images jusqu'à la taille du train complet (même nombre d'itérations partout) ;
    repeat=False les présente une seule fois par époque.

    Relancer avec le même run_dir et les mêmes réglages reprend aux points manquants. Les résultats,
    une ligne par entraînement, sont écrits dans results.csv et leur moyenne sur les folds dans summary.csv.
    """
    folds_dir, config, run_dir = (Path(p).resolve() for p in (folds_dir, config, run_dir))
    points = [int(n) for n in points]
    folds = read_folds(folds_dir)
    largest = min(table.PATIENT.nunique() for table, _ in folds.values())
    if not points or points != sorted(set(points)) or points[0] < 1 or points[-1] > largest:
        raise ValueError(f"points doit être strictement croissant, entre 1 et {largest} patients.")

    settings = yaml.safe_load(config.read_text(encoding="utf8"))
    # `points` n'est pas comparé : ajouter des tailles à un run existant est permis, les tirages sont emboîtés.
    manifest = dict(model=str(initial_weights), folds_dir=str(folds_dir), settings=settings, seed=seed,
                    repeat=repeat, confidence=confidence, batch=batch, amp=amp,
                    images={str(f): [t.NAME.tolist(), v.NAME.tolist()] for f, (t, v) in folds.items()})
    manifest_path = run_dir / "environment.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf8")) != json.loads(json.dumps(manifest)):
            raise ValueError(f"Réglages ou folds différents de ceux du run existant : {run_dir}")
    elif run_dir.exists():
        raise FileExistsError(f"Le dossier existe déjà sans environment.json : {run_dir}")
    publish({manifest_path: json.dumps(manifest, indent=2)})

    runtime = dict(confidence=confidence, device=device, batch=batch, workers=workers)
    records = []
    for fold, (train_table, val_table) in folds.items():
        for n, subset in nested_subsets(train_table, points, [seed, fold]).items():
            folder = run_dir / f"fold_{fold}" / f"n{n:03d}"
            done = folder / "metrics.json"
            if not done.is_file():
                if folder.exists():  # entraînement interrompu
                    shutil.rmtree(folder)
                dataset_yaml, unique_yaml = folder / "dataset.yaml", folder / "dataset_unique.yaml"
                presented = repeat_images(subset, len(train_table)) if repeat else subset
                publish({folder / "train.csv": subset.to_csv(index=False),
                         folder / "train.txt": image_list(presented, ROOT),
                         folder / "train_unique.txt": image_list(subset, ROOT),
                         folder / "val.txt": image_list(val_table, ROOT),
                         dataset_yaml: descriptor(folder),
                         unique_yaml: descriptor(folder).replace("train.txt", "train_unique.txt")})
                print(f"Fold {fold}/{len(folds)} · {n} patients ({len(subset)} images uniques) · "
                      f"{settings.get('epochs', 100)} époques de {len(presented)} images", flush=True)
                with _quiet(quiet):
                    weights, train_metrics, train_images = train(
                        initial_weights, config, dataset_yaml, subset,
                        eval_yaml=unique_yaml, cache=cache, amp=amp, **runtime)
                    val_metrics, val_images = test(weights, dataset_yaml, val_table, "val",
                                                   imgsz=settings.get("imgsz", 512), **runtime)
                record = dict(fold=fold, n_patients=n, n_images=len(subset), n_images_per_epoch=len(presented),
                              **{f"train_{k}": v for k, v in train_metrics.items()},
                              **{f"val_{k}": v for k, v in val_metrics.items()})
                publish({folder / "per_image.csv": pd.concat([train_images, val_images]).to_csv(index=False),
                         done: json.dumps(record, indent=2)})
            record = json.loads(done.read_text(encoding="utf8"))
            records.append(record)
            print(f"Fold {fold} · {n} patients ({record['n_images']} images) · "
                  f"Dice train {record['train_dice']:.3f} · val {record['val_dice']:.3f} · "
                  f"{record['train_minutes']:.1f} min")
            results = pd.DataFrame(records)
            publish({run_dir / "results.csv": results.to_csv(index=False),
                     run_dir / "summary.csv": summarize_curve(results).to_csv(index=False)})
    return results


def summarize_curve(results):
    """Moyenne et écart-type entre folds pour chaque taille."""
    metrics = [c for c in results if c not in {"fold", "n_patients", "n_images", "n_images_per_epoch"}]
    grouped = results.groupby("n_patients")
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_images_mean", grouped.n_images.mean())
    summary.insert(0, "n_folds", grouped.size())
    return summary.reset_index()


def _lighten(color, amount=.55):
    return tuple(1 - (1 - channel) * (1 - amount) for channel in to_rgb(color))


def _save(fig, savename):
    """Le format suit l'extension (.eps, .pdf, .png…) ; les polices sont incorporées en TrueType."""
    with plt.rc_context({"ps.fonttype": 42, "pdf.fonttype": 42}):
        fig.savefig(savename, dpi=180)


def _plot_series(ax, summary, column, label, color, marker="o"):
    x = summary.n_images_mean
    ax.plot(x, summary[f"{column}_mean"], color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.2, label=label)


def _finish_axes(ax, results, summary, ylabel, title):
    x = summary.n_images_mean
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{images:.0f}\n({n})" for images, n in zip(x, summary.n_patients)])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="Images d'entraînement, moyenne des folds (patients)", ylabel=ylabel,
           title=f"{title}, {results.fold.nunique()} folds (moyenne)")
    ax.grid(axis="y", color="#e6e6e6")  # couleurs opaques : l'EPS ne gère pas la transparence
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_metrics(results, metrics=tuple(METRICS), split="val", savename=None):
    """Une courbe par métrique (moyenne des folds) ; split vaut "val" ou "train"."""
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"Métriques inconnues : {sorted(unknown)}. Choix : {list(METRICS)}")
    summary = summarize_curve(results)
    fig, ax = plt.subplots(figsize=(8, 5.4), layout="constrained")
    for metric in metrics:
        _plot_series(ax, summary, f"{split}_{metric}", *METRICS[metric])
    title = {"val": "Learning curve en validation", "train": "Learning curve sur l'entraînement"}[split]
    _finish_axes(ax, results, summary, "Score", title)
    fig.legend(frameon=False, loc="outside lower center", ncols=len(metrics))
    if savename is not None:
        _save(fig, savename)
    return fig


def plot_learning_curve(results, metric="dice", savename=None):
    """Score d'entraînement et de validation : moyenne des folds, et chaque fold en points."""
    summary = summarize_curve(results)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for split, label, color in (("train", "Entraînement", SERIES[0]), ("val", "Validation", SERIES[1])):
        name = f"{split}_{metric}"
        _plot_series(ax, summary, name, label, color)
        ax.scatter(results.n_patients.map(summary.set_index("n_patients").n_images_mean), results[name],
                   s=14, color=_lighten(color), lw=0)
    _finish_axes(ax, results, summary, METRICS[metric][0], "Learning curve")
    ax.legend(frameon=False, loc="lower right")
    if savename is not None:
        _save(fig, savename)
    return fig
