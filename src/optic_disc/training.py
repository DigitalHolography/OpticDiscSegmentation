import gc
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import LOCAL_RANK, RANK
from ultralytics.utils.torch_utils import strip_optimizer, torch_distributed_zero_first

from .paths import ROOT


def train_kfold(folds_dir, config, initial_weights, run_dir, *, device=0, batch=8, workers=0, cache=False, amp=True):
    folds_dir, config, run_dir = (Path(p).resolve() for p in (folds_dir, config, run_dir))
    initial_weights = str(initial_weights)
    settings = yaml.safe_load(config.read_text(encoding="utf8"))
    runtime = dict(device=device, batch=batch, workers=workers, cache=cache, amp=amp)
    overview = pd.read_csv(folds_dir / "partitions.csv")
    descriptors = [(int(f), folds_dir / f"fold_{f}" / "dataset.yaml") for f in overview.fold]
    for _, descriptor in descriptors:
        if not descriptor.is_file():
            raise FileNotFoundError(descriptor)
    if run_dir.exists():
        raise FileExistsError("Choisir un nouveau nom EXPERIMENT : le dossier existe déjà.")
    run_dir.mkdir(parents=True)
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "pyyaml", "pandas")}
    manifest = dict(model=initial_weights, folds_dir=folds_dir.relative_to(ROOT).as_posix(), config=config.relative_to(ROOT).as_posix(), settings=settings, runtime=runtime,
                    versions=versions, python=sys.version, os=platform.platform())
    (run_dir / "environment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    records = []
    for fold, descriptor in descriptors:
        print(f"\n===== FOLD {fold}/{len(descriptors)} =====")
        started = time.perf_counter()
        model = YOLO(initial_weights)  # fresh pretrained weights, never previous fold weights
        model.train(data=str(descriptor.resolve()), cfg=str(config), **runtime,
                    project=str(run_dir), name=f"fold_{fold}", exist_ok=False)
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        if not best.is_file():
            raise FileNotFoundError(best)
        history = pd.read_csv(best.parent.parent / "results.csv")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        evaluator = YOLO(str(best))
        metrics = evaluator.val(data=str(descriptor.resolve()), split="val",
                                imgsz=settings.get("imgsz", 512), device=runtime["device"], batch=runtime["batch"],
                                workers=runtime["workers"], plots=False, project=str(run_dir),
                                name=f"evaluation_{fold}", exist_ok=False)
        record = dict(fold=fold, mask_mAP50=float(metrics.seg.map50),
                      mask_mAP50_95=float(metrics.seg.map),
                      epochs_completed=len(history), minutes=(time.perf_counter() - started) / 60,
                      best_checkpoint=str(best.relative_to(ROOT)))
        records.append(record)
        pd.DataFrame(records).to_csv(run_dir / "fold_metrics.csv", index=False)
        print(record)
        del evaluator, metrics
        gc.collect()
        torch.cuda.empty_cache()

    results = pd.DataFrame(records)
    results[["mask_mAP50", "mask_mAP50_95"]].agg(["mean", "std"]).to_csv(run_dir / "summary_metrics.csv")
    return results


def preview_predictions(run_dir, *, device=None):
    manifest = json.loads((run_dir / "environment.json").read_text(encoding="utf8"))
    device = manifest["runtime"]["device"] if device is None else device
    folds_dir = ROOT / manifest["folds_dir"]
    results = pd.read_csv(run_dir / "fold_metrics.csv")
    for row in results.itertuples():
        inspector = YOLO(str(ROOT / row.best_checkpoint))
        examples = [Path(path) for path in sorted((folds_dir / f"fold_{row.fold}" / "val.txt").read_text(encoding="utf8").splitlines())[:2]]
        for image in examples:
            prediction = inspector.predict(source=str(image), imgsz=manifest["settings"].get("imgsz", 512),
                                           device=device, conf=0.25, save=False, verbose=False)[0]
            reference = cv2.imread(str(folds_dir.parent / "masks" / f"{image.stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
            if reference is None:
                raise ValueError(f"Masque illisible : {image.name}")
            reference = reference > (0 if reference.max() <= 1 else 127)
            rgb = cv2.cvtColor(prediction.orig_img, cv2.COLOR_BGR2RGB)
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(rgb)
            if reference.any():
                axes[0].contour(reference.astype(float), levels=[0.5], colors="lime", linewidths=1)
            axes[0].set_title("Contour de référence PNG")
            axes[1].imshow(cv2.cvtColor(prediction.plot(), cv2.COLOR_BGR2RGB))
            axes[1].set_title("Prédiction YOLO")
            for axis in axes:
                axis.axis("off")
            fig.suptitle(f"Fold {row.fold} — {image.name}")
            plt.tight_layout()
            plt.show()
            plt.close(fig)
        del inspector
        gc.collect()
        torch.cuda.empty_cache()


class NoValidationSegmentationTrainer(SegmentationTrainer):
    """Entraîne sans aucun passage de validation, y compris à la dernière époque et en fin d'entraînement.

    Les métriques de validation restent à 0 dans results.csv ; best.pt est identique à last.pt.
    """

    def validate(self):
        return self.metrics, None

    def final_eval(self):
        with torch_distributed_zero_first(LOCAL_RANK):
            if RANK in {-1, 0}:
                for checkpoint in (self.last, self.best):
                    if checkpoint.exists():
                        strip_optimizer(checkpoint)
        # SegmentMetrics jamais calculé : son affichage plante. model.train() renverra à la place
        # les métriques d'entraînement enregistrées dans le checkpoint.
        if self.validator is not None:
            self.validator.metrics = None
