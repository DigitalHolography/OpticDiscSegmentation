"""Benchmark des tailles de YOLO26-seg (n, s, m, l, x) en validation croisée sur les folds patient.

Pour chaque taille et chaque fold : entraînement sur tout le train du fold (`learning_curve.train`, sans
validation), puis évaluation sur la validation du fold (`learning_curve.test`). Dice et IoU sont des
moyennes par patient, le mAP50-95 est le mAP masque d'Ultralytics. Le tableau donne moyenne ± écart-type
sur les folds, la taille du modèle et un temps d'inférence mesuré sur GPU, image par image.
"""
import json
import platform
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from .folds import descriptor, image_list, publish
from .learning_curve import _free_memory, _quiet, read_folds, test, train
from .paths import ROOT

SIZES = {"n": "Nano", "s": "Small", "m": "Medium", "l": "Large", "x": "XLarge"}


def model_size(weights, imgsz=512):
    """Paramètres (millions), GFLOPs à imgsz et taille du fichier de poids (Mo)."""
    model = YOLO(str(weights))
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    gflops = get_flops(model.model, imgsz)
    del model
    _free_memory()
    return dict(params_M=params, gflops=gflops, weights_MB=Path(weights).stat().st_size / 2**20)


def inference_time(weights, images, *, imgsz=512, confidence=0.25, device=0, warmup=20):
    """Temps par image (ms), batch 1, images déjà chargées en mémoire (pas de lecture disque).

    `inference_ms` est le passage dans le réseau ; `total_ms` ajoute le prétraitement et le post-traitement
    (NMS, masques à la résolution d'origine), mesurés par Ultralytics avec synchronisation CUDA.
    """
    model = YOLO(str(weights))
    arrays = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in images]
    options = dict(imgsz=imgsz, conf=confidence, device=device, classes=[0], retina_masks=True,
                   augment=False, save=False, verbose=False)
    for i in range(warmup):
        model.predict(source=arrays[i % len(arrays)], **options)
    speeds = []
    for image in arrays:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        speed = model.predict(source=image, **options)[0].speed
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        speeds.append(dict(speed, wall=(time.perf_counter() - started) * 1000))
    speeds = pd.DataFrame(speeds)
    del model
    _free_memory()
    total = speeds.preprocess + speeds.inference + speeds.postprocess
    return dict(inference_ms=float(speeds.inference.median()), total_ms=float(total.median()),
                wall_ms=float(speeds.wall.median()), fps=1000 / float(speeds.wall.median()),
                n_timed_images=len(speeds))


def benchmark_model_sizes(folds_dir, config, run_dir, sizes=tuple(SIZES), *, models_dir=ROOT / "models",
                          timing_images=None, confidence=0.25, device=0, batch=8, workers=0, cache=False,
                          amp=True, quiet=True):
    """Entraîne et évalue chaque taille sur chaque fold, puis mesure taille et vitesse.

    Relancer avec le même run_dir reprend aux entraînements manquants. Une ligne par (taille, fold) est
    écrite dans results.csv ; la vitesse, mesurée avec le modèle du fold 1, dans speed.csv.
    `timing_images` : images utilisées pour le chronométrage (par défaut, la validation du fold 1).
    """
    folds_dir, config, run_dir = (Path(p).resolve() for p in (folds_dir, config, run_dir))
    folds = read_folds(folds_dir)
    settings = yaml.safe_load(config.read_text(encoding="utf8"))
    imgsz = settings.get("imgsz", 512)
    manifest = dict(folds_dir=str(folds_dir), settings=settings, confidence=confidence, batch=batch, amp=amp,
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
    for size in sizes:
        initial_weights = Path(models_dir) / f"yolo26{size}-seg.pt"
        for fold, (train_table, val_table) in folds.items():
            folder = run_dir / size / f"fold_{fold}"
            done = folder / "metrics.json"
            if not done.is_file():
                if folder.exists():  # entraînement interrompu
                    shutil.rmtree(folder)
                dataset_yaml = folder / "dataset.yaml"
                publish({folder / "train.txt": image_list(train_table, ROOT),
                         folder / "val.txt": image_list(val_table, ROOT),
                         dataset_yaml: descriptor(folder)})
                print(f"YOLO26{size} · fold {fold}/{len(folds)} · {len(train_table)} images d'entraînement",
                      flush=True)
                with _quiet(quiet):
                    weights, train_metrics, train_images = train(initial_weights, config, dataset_yaml, train_table,
                                                                 cache=cache, amp=amp, **runtime)
                    val_metrics, val_images = test(weights, dataset_yaml, val_table, "val", imgsz=imgsz, **runtime)
                record = dict(size=size, fold=fold, weights=str(Path(weights).relative_to(ROOT).as_posix()),
                              **{f"train_{k}": v for k, v in train_metrics.items()},
                              **{f"val_{k}": v for k, v in val_metrics.items()})
                publish({folder / "per_image.csv": pd.concat([train_images, val_images]).to_csv(index=False),
                         done: json.dumps(record, indent=2)})
            record = json.loads(done.read_text(encoding="utf8"))
            records.append(record)
            print(f"YOLO26{size} · fold {fold} · Dice val {record['val_dice']:.3f} · "
                  f"mAP50-95 val {record['val_mAP50_95']:.3f} · {record['train_minutes']:.1f} min", flush=True)
            publish({run_dir / "results.csv": pd.DataFrame(records).to_csv(index=False)})

    # Chronométrage refait à chaque appel : il dépend de la machine, pas de l'entraînement.
    first_fold = min(folds)
    if timing_images is None:
        timing_images = [ROOT / p for p in folds[first_fold][1].IMAGE_PATH]
    speed = []
    for size in sizes:
        weights = ROOT / json.loads((run_dir / size / f"fold_{first_fold}" / "metrics.json")
                                    .read_text(encoding="utf8"))["weights"]
        speed.append(dict(size=size, **model_size(weights, imgsz),
                          **inference_time(weights, timing_images, imgsz=imgsz, confidence=confidence,
                                           device=device)))
    speed = pd.DataFrame(speed)
    gpu = torch.cuda.get_device_name(device) if torch.cuda.is_available() and device != "cpu" else platform.processor()
    publish({run_dir / "speed.csv": speed.to_csv(index=False),
             run_dir / "speed.json": json.dumps(dict(device=gpu, imgsz=imgsz, batch=1, precision="fp32",
                                                     retina_masks=True, statistic="median over images",
                                                     torch=torch.__version__), indent=2)})
    return pd.DataFrame(records), speed


def summary_table(results, speed, metrics=("dice", "iou", "mAP50_95")):
    """Une ligne par taille : métriques de validation (moyenne et écart-type sur les folds), taille et vitesse."""
    grouped = results.groupby("size", sort=False)
    table = pd.DataFrame({"Model": [f"YOLO26{s}-seg" for s in grouped.groups]})
    for metric in metrics:
        stats = grouped[f"val_{metric}"].agg(["mean", "std"]).reset_index(drop=True)
        table[f"{metric}_mean"], table[f"{metric}_std"] = stats["mean"], stats["std"]
    table["train_minutes"] = grouped.train_minutes.mean().reset_index(drop=True)
    return table.join(speed.drop(columns="size").reset_index(drop=True))


def format_table(table, metrics=("dice", "iou", "mAP50_95")):
    """Tableau lisible : « moyenne ± écart-type » pour les métriques, la meilleure valeur en gras en LaTeX."""
    names = {"dice": "Dice", "iou": "IoU", "mAP50_95": "Mask mAP50–95"}
    shown = pd.DataFrame({"Model": table.Model})
    for metric in metrics:
        shown[names[metric]] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(table[f"{metric}_mean"], table[f"{metric}_std"])]
    shown["Params (M)"] = table.params_M.map("{:.1f}".format)
    shown["GFLOPs"] = table.gflops.map("{:.1f}".format)
    shown["Weights (MB)"] = table.weights_MB.map("{:.1f}".format)
    shown["Inference (ms)"] = table.inference_ms.map("{:.1f}".format)
    shown["Total (ms)"] = table.total_ms.map("{:.1f}".format)
    return shown


def to_latex(table, metrics=("dice", "iou", "mAP50_95"), caption=None, label="tab:model_sizes"):
    shown = format_table(table, metrics)
    for metric, column in zip(metrics, shown.columns[1:1 + len(metrics)]):
        best = table[f"{metric}_mean"].idxmax()
        shown.loc[best, column] = rf"\textbf{{{shown.loc[best, column]}}}"
    shown = shown.apply(lambda c: c.str.replace("±", r"$\pm$", regex=False))
    return shown.to_latex(index=False, escape=False, caption=caption, label=label, column_format="l" + "c" * (shown.shape[1] - 1))
