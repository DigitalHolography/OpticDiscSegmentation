from datetime import datetime, timezone
from pathlib import Path
import gc
import importlib.metadata
import json
import platform

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from .metrics import measure_masks, summarize
from .paths import ROOT
from .plotting import distribution_figures, galleries, learning_figures


def _read_histories(run_dir, folds):
    histories = {}
    required = ['train/seg_loss', 'val/seg_loss', 'train/box_loss', 'val/box_loss',
                'train/cls_loss', 'val/cls_loss', 'metrics/mAP50(M)',
                'metrics/mAP50-95(M)', 'metrics/precision(M)', 'metrics/recall(M)', 'lr/pg0', 'time']
    for fold in folds:
        history = pd.read_csv(run_dir / f'fold_{fold}' / 'results.csv')
        history.columns = history.columns.str.strip()
        missing = set(['epoch'] + required) - set(history.columns)
        if missing:
            raise ValueError(f'Fold {fold}, colonnes manquantes : {sorted(missing)}')
        history = history.apply(pd.to_numeric, errors='raise')
        # Ultralytics logs NaN validation losses for epochs without any matched
        # prediction (early training); they are left as gaps in the curves.
        val_losses = [c for c in history.columns if c.startswith('val/') and c.endswith('_loss')]
        strict = history.drop(columns=val_losses)
        if history.empty or history.epoch.duplicated().any() or not np.isfinite(strict.to_numpy()).all():
            raise ValueError(f'Historique vide, doublons ou valeurs non finies : fold {fold}')
        if np.isinf(history[val_losses].to_numpy()).any():
            raise ValueError(f'Pertes de validation infinies : fold {fold}')
        if not np.array_equal(history.epoch.to_numpy(), np.arange(1, len(history) + 1)):
            raise ValueError(f'Époques non consécutives : fold {fold}')
        if (history.time.diff().dropna() < 0).any():
            raise ValueError(f'Temps cumulé non monotone : fold {fold}')
        histories[fold] = history.set_index('epoch')
    common_epochs = sorted(set.intersection(*(set(h.index) for h in histories.values())))
    if len(common_epochs) < 2:
        raise ValueError('Au moins deux époques communes sont requises.')
    training_history = pd.concat([h.reset_index().assign(fold=f) for f, h in histories.items()], ignore_index=True)

    return histories, common_epochs, training_history


def _read_checkpoints(run_dir, folds):
    checkpoint_rows = []
    metric_names = {'mask_mAP50_95': 'metrics/mAP50-95(M)', 'mask_mAP50': 'metrics/mAP50(M)',
                    'mask_precision': 'metrics/precision(M)', 'mask_recall': 'metrics/recall(M)'}
    for fold in folds:
        checkpoint = run_dir / f'fold_{fold}' / 'weights' / 'best.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        metrics = saved.get('train_metrics') or {}
        if any(key not in metrics for key in metric_names.values()):
            raise ValueError(f'Métriques du checkpoint indisponibles : {checkpoint}')
        epoch = saved.get('epoch', -1)
        # Stripped checkpoints use -1. Embedded train_results may contain the entire
        # run, so its last row does not reliably identify the selected epoch.
        best_epoch = int(epoch) + 1 if epoch is not None and epoch >= 0 else pd.NA
        checkpoint_rows.append(dict(fold=fold, best_epoch=best_epoch,
                                    metric_source='best.pt: train_metrics (validation finale)',
                                    **{name: float(metrics[key]) for name, key in metric_names.items()}))
        del saved
    checkpoint_metrics = pd.DataFrame(checkpoint_rows)
    checkpoint_metrics['best_epoch'] = checkpoint_metrics.best_epoch.astype('Int64')
    checkpoint_summary = checkpoint_metrics[list(metric_names)].agg(['mean', 'std'])

    return checkpoint_metrics, checkpoint_summary


def _predict_validation(run_dir, validations, image_paths, imgsz, confidence_threshold, device, gallery):
    folds = list(validations)
    reference_masks = {}
    rows, predicted_masks = [], {}
    for fold in folds:
        checkpoint = run_dir / f'fold_{fold}' / 'weights' / 'best.pt'
        model = YOLO(str(checkpoint))
        for info in validations[fold].sort_values("NAME").itertuples():
            name = info.NAME
            image = image_paths[name]
            raw = cv2.imread(str(ROOT / info.MASK_PATH), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Masque illisible : {name}")
            ref = raw > (0 if raw.max() <= 1 else 127)
            if gallery:
                reference_masks[name] = ref
            result = model.predict(source=str(image), imgsz=imgsz, conf=confidence_threshold, device=device,
                                   classes=[0], retina_masks=True, augment=False,
                                   save=False, verbose=False)[0]
            count = len(result.boxes) if result.boxes is not None else 0
            confidence = np.nan
            pred = np.zeros_like(ref)
            if count:
                if result.masks is None or len(result.masks.data) != count:
                    raise ValueError(f'Boîtes et masques incohérents : {name}')
                index = int(result.boxes.conf.argmax().item())
                confidence = float(result.boxes.conf[index].item())
                raw = result.masks.data[index].detach().cpu().numpy()
                if raw.shape != ref.shape:
                    raise ValueError(f'Dimensions prédites {raw.shape} != référence {ref.shape} : {name}')
                pred = raw > 0.5
            predicted_masks[name] = pred
            rows.append(dict(NAME=name, PATIENT=info.PATIENT, SIDE=info.SIDE, fold=fold,
                             confidence=confidence, n_predictions=count,
                             missing_detection=count == 0, multiple_predictions=count > 1,
                             empty_selected_mask=count > 0 and not pred.any(),
                             **measure_masks(pred, ref)))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'Fold {fold}/{len(folds)} terminé.')
    per_image = pd.DataFrame(rows).sort_values(['fold', 'NAME']).reset_index(drop=True)


    return per_image, predicted_masks, reference_masks


def benchmark_kfold(run_dir, *, folds_dir=None, imgsz=None, confidence_threshold=0.25, device=None, gallery=True, show_all=False, extra_losses=False, bootstrap_seed=42, bootstrap_repeats=10000):
    run_dir = Path(run_dir).resolve()
    experiment = run_dir.name
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf8"))
    if folds_dir is None:
        if "folds_dir" not in environment:
            raise ValueError("Pour un ancien run, indiquer explicitement folds_dir après préparation.")
        folds_dir = ROOT / environment["folds_dir"]
    folds_dir = Path(folds_dir)
    imgsz = environment["settings"].get("imgsz", 512) if imgsz is None else imgsz
    device = (0 if torch.cuda.is_available() else "cpu") if device is None else device
    partitions = pd.read_csv(folds_dir / "partitions.csv")
    consistency = pd.read_csv(folds_dir / "polygon_png_consistency.csv")
    folds = list(map(int, partitions.fold))
    validations = {f: pd.read_csv(folds_dir / f"fold_{f}" / "valid.csv", dtype=str, keep_default_na=False) for f in folds}
    image_paths = {row.NAME: ROOT / row.IMAGE_PATH for table in validations.values() for row in table.itertuples()}
    histories, common_epochs, training_history = _read_histories(run_dir, folds)
    overview = partitions.copy()
    overview['epochs_completed'] = [len(histories[f]) for f in overview.fold]
    overview['training_minutes'] = [histories[f].time.iloc[-1] / 60 for f in overview.fold]
    checkpoint_metrics, checkpoint_summary = _read_checkpoints(run_dir, folds)
    overview['best_epoch'] = overview.fold.map(checkpoint_metrics.set_index('fold').best_epoch).astype('Int64')
    per_image, predicted_masks, reference_masks = _predict_validation(
        run_dir, validations, image_paths, imgsz, confidence_threshold, device, gallery
    )
    per_patient, global_summary, fold_summary, failures, patient_overview = summarize(per_image, bootstrap_seed, bootstrap_repeats)
    training_figures = learning_figures(histories, training_history, common_epochs, extra_losses)
    for row in checkpoint_metrics.itertuples():
        if pd.notna(row.best_epoch) and row.best_epoch in histories[row.fold].index:
            for ax, metric in zip(training_figures['training_mask_map'].axes,
                                  ['metrics/mAP50-95(M)', 'metrics/mAP50(M)']):
                ax.scatter([row.best_epoch], [histories[row.fold].loc[row.best_epoch, metric]],
                           color=plt.get_cmap('tab10')((row.fold - 1) % 10), marker='*', s=100, zorder=5)
    summary_figure, patient_summary_figure = distribution_figures(per_image, per_patient, folds)
    gallery_figures = galleries(per_image, image_paths, reference_masks, predicted_masks, show_all) if gallery else []
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = ROOT / 'runs' / 'benchmarks' / f'{experiment}_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    for name, table in [('training_history', training_history), ('training_overview', overview),
                        ('checkpoint_metrics', checkpoint_metrics),
                        ('checkpoint_summary', checkpoint_summary.rename_axis('statistic').reset_index()),
                        ('patient_overview', patient_overview), ('per_image', per_image), ('per_patient', per_patient),
                        ('global_summary', global_summary), ('fold_summary', fold_summary),
                        ('failures_by_fold', failures), ('partitions', partitions),
                        ('polygon_png_consistency', consistency)]:
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    mask_dir = output / 'predicted_masks'
    mask_dir.mkdir()
    for name, mask in predicted_masks.items():
        if not cv2.imwrite(str(mask_dir / f'{Path(name).stem}_pred.png'), mask.astype(np.uint8) * 255):
            raise IOError(f'Échec de sauvegarde du masque : {name}')
    summary_figure.savefig(output / 'metric_distributions.png', dpi=160, bbox_inches='tight')
    patient_summary_figure.savefig(output / 'patient_metric_distributions.png', dpi=160, bbox_inches='tight')
    for name, fig in training_figures.items():
        fig.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(output / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    for name, fig in gallery_figures:
        fig.savefig(output / f'gallery_{name}.png', dpi=140, bbox_inches='tight')
        plt.close(fig)
    plt.close(summary_figure)
    plt.close(patient_summary_figure)
    versions = {name: importlib.metadata.version(name) for name in
                ['ultralytics', 'torch', 'numpy', 'pandas', 'opencv-python', 'matplotlib']}
    manifest = dict(experiment=experiment, training=environment, folds_dir=str(folds_dir), created_utc=stamp, root=str(ROOT),
                    imgsz=imgsz, confidence=confidence_threshold, device=str(device), retina_masks=True,
                    selection='highest confidence among class 0 predictions; no morphological postprocessing',
                    reference='binary PNG at original resolution',
                    missing='Dice/IoU=0, signed area error=-1, center unavailable',
                    primary_aggregation='mean of per-patient means',
                    bootstrap=dict(seed=bootstrap_seed, repeats=bootstrap_repeats,
                                   unit='patient', method='percentile', metrics=['dice', 'iou']),
                    training_curves=dict(common_epochs=common_epochs, mean='unweighted over all folds',
                                         spread='sample standard deviation, ddof=1; not a confidence interval',
                                         interpolation=False, extrapolation=False,
                                         nan_validation_losses='NaN val/*_loss (no matched prediction) kept as gaps',
                                         checkpoint_epoch='unavailable when stripped; never inferred from metric maxima',
                                         checkpoint_metrics='best.pt train_metrics, final validation'),
                    versions=versions, python=platform.python_version(),
                    checkpoints=[dict(fold=f, path=str(run_dir / f'fold_{f}' / 'weights' / 'best.pt')) for f in folds])
    (output / 'benchmark_config.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Résultats sauvegardés :', output)
    return output
