import base64
from html import escape
import json
from pathlib import Path

import pandas as pd

from .diameter import METHODS

STYLE = (
    "body{font:15px/1.5 system-ui,sans-serif;color:#191919;background:#f4f6fa;margin:0}"
    "main{max-width:1180px;margin:auto;padding:2rem 1rem 3rem}h1{font-size:clamp(1.6rem,4vw,2.3rem);margin:.2em 0}"
    "h2{margin-top:0}.muted{color:#666}section{background:#fff;border:1px solid #dfe5ef;border-radius:12px;"
    "padding:clamp(1rem,3vw,1.8rem);margin-top:1.4rem}img{display:block;max-width:100%;height:auto}"
    ".tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.8rem;margin-top:1rem}"
    ".tile{background:#fff;border:1px solid #dfe5ef;border-radius:10px;padding:.8rem 1rem}"
    ".tile b{display:block;font-size:1.75rem;font-variant-numeric:tabular-nums;line-height:1.2}"
    ".tile span{color:#666;font-size:.85rem}.warn{background:#fff4e5;border-color:#f2a600}"
    ".scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}"
    "th,td{padding:.4rem .7rem;border-bottom:1px solid #dfe5ef;text-align:right}thead{background:#edf1f8}"
    "th:first-child,td:first-child{text-align:left}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:.9rem}"
    "figure{margin:0;border:1px solid #dfe5ef;border-radius:8px;overflow:hidden;background:#fff}"
    "figcaption{padding:.5rem .7rem;font-size:.85rem}figcaption b{font-variant-numeric:tabular-nums}"
    "details{margin-top:.8rem;border:1px solid #dfe5ef;border-radius:8px;padding:.6rem .85rem}"
    "summary{font-weight:650;cursor:pointer}.legend i{display:inline-block;width:.9em;height:.25em;"
    "vertical-align:middle;margin:0 .3em 0 .8em}"
)


def _num(value, digits=3, percent=False):
    if value is None or pd.isna(value):
        return "—"
    value = 100 * value if percent else value
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−") + (" %" if percent else "")


def _picture(path, label):
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img alt="{escape(label)}" loading="lazy" src="data:image/png;base64,{encoded}">'


def _table(frame, digits=3):
    return '<div class="scroll">' + frame.to_html(index=False, na_rep="—", float_format=lambda v: _num(v, digits),
                                                   border=0) + "</div>"


def _cards(directory, frame):
    cards = []
    for row in frame.itertuples():
        confidence = "aucune détection" if pd.isna(row.confidence) else f"confiance <b>{_num(row.confidence)}</b>"
        side = f", œil {escape(str(row.SIDE))}" if str(row.SIDE) not in ("", "nan") else ""
        cards.append(
            f"<figure>{_picture(directory / 'overlays' / f'{Path(row.NAME).stem}.png', row.NAME)}"
            f"<figcaption><b>{escape(row.NAME)}</b> — patient {escape(str(row.PATIENT))}{side}<br>"
            f"Dice <b>{_num(row.dice)}</b> · IoU <b>{_num(row.iou)}</b> · {confidence} · "
            f"{row.n_predictions} détection{'s' if row.n_predictions > 1 else ''}<br>"
            f"Surface {_num(row.area_error_signed, 1, True)} · centre {_num(row.center_distance_px, 1)} px"
            f"</figcaption></figure>")
    return '<div class="grid">' + "".join(cards) + "</div>"


def _summary_table(summary):
    labels = {"dice": "Dice", "iou": "IoU", "area_error_signed": "Erreur de surface signée",
              "area_error_abs": "Erreur de surface absolue", "center_distance_px": "Distance des centres (px)",
              "center_distance_normalized": "Distance des centres / diamètre"}
    rows = []
    for metric, label in labels.items():
        patient = summary[(summary.level == "patient") & (summary.metric == metric)].iloc[0]
        image = summary[(summary.level == "image") & (summary.metric == metric)].iloc[0]
        ci = (f"[{_num(patient.ci95_low)} ; {_num(patient.ci95_high)}]"
              if "ci95_low" in patient and pd.notna(patient.ci95_low) else "—")
        rows.append({"Métrique": label, "Moyenne patients": _num(patient["mean"]), "IC 95 %": ci,
                     "Écart-type patients": _num(patient["std"]), "Moyenne images": _num(image["mean"]),
                     "Médiane images": _num(image["median"]), "Q25 images": _num(image.q25),
                     "Min images": _num(image.minimum), "Max images": _num(image.maximum)})
    return _table(pd.DataFrame(rows))


def write_test_report(directory):
    """Regenerate the self-contained test report from the exported tables and figures."""
    directory = Path(directory)
    config = json.loads((directory / "test_config.json").read_text(encoding="utf-8"))
    per_image = pd.read_csv(directory / "per_image.csv", dtype={"NAME": str, "PATIENT": str, "SIDE": str},
                            keep_default_na=False, na_values=[""])
    per_image["SIDE"] = per_image.SIDE.fillna("")
    per_patient = pd.read_csv(directory / "per_patient.csv", dtype={"PATIENT": str})
    summary = pd.read_csv(directory / "global_summary.csv")
    diameter = pd.read_csv(directory / "diameter_summary.csv")
    curve = pd.read_csv(directory / "confidence_curve.csv")
    count = config.get("gallery_count", 6)

    def stat(metric, column="mean", level="patient"):
        return summary.loc[(summary.level == level) & (summary.metric == metric), column].iloc[0]

    n_images, n_patients = len(per_image), per_patient.PATIENT.nunique()
    n_detected = int((~per_image.missing_detection.astype(bool)).sum())
    mask_diameter = diameter.set_index("method").loc["mask"]
    title = f"Test final — {escape(config['experiment'])}"
    tiles = [
        (_num(stat("dice")), f"Dice moyen par patient<br>IC 95 % [{_num(stat('dice', 'ci95_low'))} ; "
                             f"{_num(stat('dice', 'ci95_high'))}]"),
        (_num(stat("iou")), f"IoU moyenne par patient<br>IC 95 % [{_num(stat('iou', 'ci95_low'))} ; "
                            f"{_num(stat('iou', 'ci95_high'))}]"),
        (_num(stat("dice", "minimum", "image")), "Dice de la pire image"),
        (f"{n_detected}/{n_images}", f"Images avec détection<br>{int(per_image.multiple_predictions.sum())} "
                                     f"avec plusieurs détections"),
        (_num(mask_diameter.mae_px, 1) + " px", "Erreur absolue moyenne du diamètre vertical (masque)"),
    ]
    sections = [
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title><style>{STYLE}</style></head><body><main>",
        f"<h1>{title}</h1>",
        f'<p class="muted">{n_images} images · {n_patients} '
        f'{"patients" if config.get("patients_known") else "images traitées comme patients"} · '
        f'seuil de confiance {_num(config["confidence"], 2)} · {config["imgsz"]} px · '
        f'généré le {pd.to_datetime(config["created_utc"][:8]).strftime("%d/%m/%Y")}<br>Poids : <code>{escape(config["weights"])}</code><br>'
        f'Jeu de test : <code>{escape(config["test_dir"])}</code></p>',
    ]
    warnings = []
    if not config.get("patients_known"):
        warnings.append("Aucun CSV patient fourni : chaque image est comptée comme un patient. "
                        "Les intervalles de confiance sont alors trop étroits si un patient a deux yeux.")
    overlap = config.get("patient_overlap_with_train")
    if overlap:
        warnings.append(f"{len(overlap)} patient(s) du test figurent aussi dans le CSV d’entraînement : "
                        f"{escape(', '.join(overlap))}. Le test n’est pas indépendant pour eux.")
    elif overlap is None:
        warnings.append("Le recouvrement des patients avec l’entraînement n’a pas été vérifié (train_csv absent).")
    sections += [f'<div class="tile warn" style="margin-top:.8rem">⚠ {w}</div>' for w in warnings]
    sections.append('<div class="tiles">' + "".join(f'<div class="tile"><b>{v}</b><span>{label}</span></div>'
                                                    for v, label in tiles) + "</div>")

    sections += [
        '<section id="performance"><h2>Performance sur le jeu de test</h2>',
        "<p>La métrique principale est la moyenne des moyennes par patient, pour que chaque patient ait le même poids. "
        "L’intervalle à 95 % vient d’un bootstrap par patient. Une image sans détection compte avec Dice = IoU = 0.</p>",
        _summary_table(summary),
        _picture(directory / "metric_distributions.png", "Distributions des métriques par image et par patient"),
    ]
    ultralytics_file = directory / "ultralytics_metrics.csv"
    if ultralytics_file.is_file():
        ultralytics = pd.read_csv(ultralytics_file).rename(columns={
            "mask_mAP50_95": "mAP50-95 (masque)", "mask_mAP50": "mAP50 (masque)",
            "mask_precision": "Précision (masque)", "mask_recall": "Rappel (masque)"})
        sections += ["<h3>Métriques Ultralytics</h3>",
                     "<p>Mêmes métriques que le tableau « Checkpoints retenus » du benchmark k-fold : validation "
                     "Ultralytics sur les polygones reconstruits depuis les masques de test, au seuil de confiance "
                     "par défaut de la validation.</p>",
                     _table(ultralytics, 4)]
    sections.append("</section>")

    ordered = per_image.sort_values(["dice", "NAME"])
    worst, best = ordered.head(count), ordered.tail(count).iloc[::-1]
    shown = set(worst.NAME) | set(best.NAME)
    uncertain = per_image[~per_image.NAME.isin(shown)].dropna(subset=["confidence"]).nsmallest(count, "confidence")
    legend = ('<p class="legend muted">Contours :<i style="background:lime"></i>référence'
              '<i style="background:magenta"></i>prédiction. Image entière à gauche, zoom sur la papille à droite.</p>')
    sections += [
        f'<section id="worst"><h2>Pires images ({len(worst)})</h2>{legend}', _cards(directory, worst), "</section>",
        f'<section id="best"><h2>Meilleures images ({len(best)})</h2>{legend}', _cards(directory, best), "</section>",
    ]

    rho = config.get("confidence_dice_spearman")
    detected = per_image.dropna(subset=["confidence"])
    sections += [
        '<section id="confidence"><h2>Confiance</h2>',
        f"<p>Confiance de la détection retenue : médiane {_num(detected.confidence.median())}, minimum "
        f"{_num(detected.confidence.min())}. Corrélation de Spearman entre confiance et Dice : "
        f"<b>{_num(rho, 2)}</b>. Une corrélation positive nette signifie qu’une confiance basse signale une "
        "segmentation à vérifier.</p>",
        "<p>Les deux courbes de droite simulent un rejet des images sous un seuil plus strict : on lit le Dice "
        "des images conservées et la part d’images conservées.</p>",
        _picture(directory / "confidence.png", "Confiance et Dice"),
    ]
    if len(uncertain):
        sections += [f"<h3>Confiances les plus faibles hors pires et meilleures images ({len(uncertain)})</h3>",
                     legend, _cards(directory, uncertain)]
    marks = curve[curve.threshold.round(3).isin([.25, .4, .5, .6, .7, .8, .9])]
    marks = marks.rename(columns={"threshold": "Seuil", "coverage": "Part conservée", "n_kept": "Images",
                                  "dice_kept": "Dice moyen conservé", "min_dice_kept": "Dice minimum conservé"})
    sections += ["<details><summary>Rejet par seuil de confiance</summary>", _table(marks, 2), "</details></section>"]

    table = diameter.assign(method=diameter.method.map(METHODS)).rename(columns={
        "method": "Méthode", "n_images": "Images", "n_valid_images": "Mesures valides", "coverage": "Couverture",
        "mae_px": "MAE patients (px)", "mae_ci95_low": "IC 95 % bas", "mae_ci95_high": "IC 95 % haut",
        "bias_px": "Biais (px)", "median_abs_error_px": "Erreur médiane (px)", "max_abs_error_px": "Erreur max (px)"})
    sections += [
        '<section id="diameter"><h2>Diamètre vertical</h2>',
        "<p>La référence est la hauteur y<sub>max</sub>−y<sub>min</sub> du masque annoté, en pixels natifs. "
        "Un biais positif signifie une surestimation.</p>",
        _table(table, 2), _picture(directory / "diameter.png", "Erreur du diamètre vertical"), "</section>",
    ]

    failures = per_image[per_image.missing_detection.astype(bool) | per_image.multiple_predictions.astype(bool)]
    columns = ["NAME", "PATIENT", "SIDE", "dice", "iou", "confidence", "n_predictions", "area_error_signed",
               "center_distance_px"]
    sections += [
        '<section id="details"><h2>Détails</h2>',
        f"<p>{n_images - n_detected} image(s) sans détection, {int(per_image.multiple_predictions.sum())} "
        "avec plusieurs détections (seule la plus confiante est évaluée).</p>",
        (_table(failures[columns]) if len(failures) else ""),
        "<details><summary>Toutes les images</summary>", _table(per_image.sort_values("dice")[columns]), "</details>",
        "<details><summary>Par patient</summary>",
        _table(per_patient.sort_values("dice")[["PATIENT", "n_images", "dice", "iou", "area_error_signed",
                                                "center_distance_px", "n_missing", "n_multiple"]]),
        "</details>",
        "<details><summary>Configuration</summary><pre>"
        + escape(json.dumps(config, indent=2, ensure_ascii=False)) + "</pre></details></section>",
        "</main></body></html>",
    ]
    output = directory / "report.html"
    output.write_text("\n".join(sections), encoding="utf-8")
    return output
