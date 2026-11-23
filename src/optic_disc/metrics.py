import numpy as np
import pandas as pd

def overlap_scores(pred, ref):
    if pred.shape != ref.shape:
        raise ValueError('Dimensions de masques différentes.')
    intersection = np.count_nonzero(pred & ref)
    a, b = np.count_nonzero(pred), np.count_nonzero(ref)
    return 2 * intersection / (a + b), intersection / (a + b - intersection)

def measure_masks(pred, ref):
    dice, iou = overlap_scores(pred, ref)
    area_ref, area_pred = int(ref.sum()), int(pred.sum())
    relative = (area_pred - area_ref) / area_ref
    if area_pred:
        center_ref = np.argwhere(ref).mean(axis=0)
        center_pred = np.argwhere(pred).mean(axis=0)
        distance = float(np.linalg.norm(center_pred - center_ref))
    else:
        distance = np.nan
    return dict(dice=dice, iou=iou, area_ref_px=area_ref, area_pred_px=area_pred,
                area_error_signed=relative, area_error_abs=abs(relative),
                center_distance_px=distance,
                center_distance_normalized=distance / (2 * np.sqrt(area_ref / np.pi)))

def summarize(per_image, seed, repeats):
    METRICS = ['dice', 'iou', 'area_error_signed', 'area_error_abs',
               'center_distance_px', 'center_distance_normalized']
    per_patient = per_image.groupby(['PATIENT', 'fold'], as_index=False)[METRICS].mean()
    patient_counts = per_image.groupby(['PATIENT', 'fold'], as_index=False).agg(
        n_images=('NAME', 'size'), n_missing=('missing_detection', 'sum'),
        n_multiple=('multiple_predictions', 'sum'), n_empty_masks=('empty_selected_mask', 'sum'),
        n_valid_centers=('center_distance_px', 'count'))
    per_patient = per_patient.merge(patient_counts, on=['PATIENT', 'fold'], validate='one_to_one')

    def descriptive(frame, level):
        return pd.DataFrame([dict(level=level, metric=m, n_valid=frame[m].count(),
                                  mean=frame[m].mean(), std=frame[m].std(),
                                  median=frame[m].median(), q25=frame[m].quantile(.25),
                                  q75=frame[m].quantile(.75), minimum=frame[m].min(),
                                  maximum=frame[m].max()) for m in METRICS])

    global_summary = pd.concat([descriptive(per_image, 'image'), descriptive(per_patient, 'patient')], ignore_index=True)
    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(0, len(per_patient), size=(repeats, len(per_patient)))
    for metric in ['dice', 'iou']:
        values = per_patient[metric].to_numpy()
        low, high = np.quantile(values[bootstrap_indices].mean(axis=1), [.025, .975])
        target = (global_summary.level == 'patient') & (global_summary.metric == metric)
        global_summary.loc[target, ['ci95_low', 'ci95_high']] = [low, high]
    fold_summaries = []
    for fold in sorted(per_image.fold.unique()):
        for frame, level in [(per_image, 'image'), (per_patient, 'patient')]:
            part = descriptive(frame[frame.fold == fold], level)
            part.insert(0, 'fold', fold)
            fold_summaries.append(part)
    fold_summary = pd.concat(fold_summaries, ignore_index=True)
    failures = per_image.groupby('fold', as_index=False).agg(
        n_images=('NAME', 'size'), n_missing=('missing_detection', 'sum'),
        n_multiple=('multiple_predictions', 'sum'), n_empty_masks=('empty_selected_mask', 'sum'),
        n_valid_centers=('center_distance_px', 'count'))
    patient_overview = global_summary[global_summary.level == 'patient'].copy()
    return per_patient, global_summary, fold_summary, failures, patient_overview
