import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _embedded_png(data, label):
    encoded = base64.b64encode(data).decode("ascii")
    return f'<img alt="{escape(label)}" src="data:image/png;base64,{encoded}">'


def write_report(directory, include_galleries=False):
    """Regenerate a self-contained report using only saved benchmark exports."""
    directory = Path(directory)
    config = json.loads((directory / "benchmark_config.json").read_text(encoding="utf8"))
    title = escape(config["experiment"])
    sections = [f'<!DOCTYPE html><html lang="fr"><meta charset="utf-8"><title>{title}</title>',
                "<style>body{font:16px system-ui;max-width:1100px;margin:3em auto}img{max-width:100%}"
                "th,td{padding:.4em;text-align:right}table{border-collapse:collapse}</style>",
                f"<h1>{title}</h1><h2>Expérience</h2>"]
    training = config.get("training", {})
    specs = {"Poids initiaux": training.get("model"), "Configuration": training.get("settings"),
             "Folds préparés": config.get("folds_dir"), "Résolution": config["imgsz"],
             "Seuil de confiance": config["confidence"]}
    sections.append("<dl>" + "".join(f"<dt>{k}</dt><dd>{escape(str(v))}</dd>" for k, v in specs.items()) + "</dl>")

    history = pd.read_csv(directory / "training_history.csv")
    sections.append("<h2>Apprentissage</h2>")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, col in zip(axes, ("train/seg_loss", "val/seg_loss", "metrics/mAP50-95(M)")):
        values = history.pivot(index="epoch", columns="fold", values=col)
        for fold in values:
            ax.plot(values[fold].dropna(), alpha=.6, label=f"Fold {fold}")
        common = values.dropna()
        mean, std = common.mean(axis=1), common.std(axis=1)
        ax.plot(mean, color="black", label="Moyenne")
        ax.fill_between(common.index, mean-std, mean+std, color="gray", alpha=.2)
        ax.set(title=col, xlabel="Époque")
    axes[0].legend(fontsize=8)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    sections.append(_embedded_png(buffer.getvalue(), "Moyenne et écart-type aux époques communes"))
    for heading, file in [("Checkpoints retenus", "checkpoint_metrics"), ("Qualité des contours par patient", "patient_overview"),
                          ("Détections absentes et multiples", "failures_by_fold")]:
        sections.append(f"<h2>{heading}</h2>")
        table = pd.read_csv(directory / f"{file}.csv")
        sections.append(table.round(4).to_html(index=False, na_rep="—"))
    sections.append("<p>Les patients de validation ont aussi servi à sélectionner les checkpoints. "
                    "Les intervalles à 95 % de Dice et IoU utilisent un bootstrap par patient.</p>")
    sections.append("<h2>Diagnostics détaillés</h2>")
    for path in sorted(directory.glob("*.png")):
        if include_galleries or not path.name.startswith("gallery_"):
            sections.append(f"<details><summary>{escape(path.stem)}</summary>{_embedded_png(path.read_bytes(), path.stem)}</details>")
    output = directory / "report.html"
    output.write_text("\n".join(sections + ["</html>"]), encoding="utf8")
    return output


def _comparison_table(summary, reference):
    metrics = list(summary["Métrique"].unique())
    means = summary.pivot(index="Expérience", columns="Métrique", values="Moyenne")
    means = means[metrics].sort_values(metrics, ascending=False)
    baseline = means.loc[reference]

    columns = ['<th scope="col">Modèle</th>']
    for metric in metrics:
        columns.extend((f'<th scope="col">{escape(metric)} moyen (%)</th>',
                        f'<th scope="col">Δ {escape(metric)} (pts)</th>'))
    rows = []
    for name, scores in means.iterrows():
        is_reference = name == reference
        row_style = ' class="reference"' if is_reference else ""
        label = f"{escape(name)} <small>Référence</small>" if is_reference else escape(name)
        cells = [f'<th scope="row">{label}</th>']
        for metric, score in scores.items():
            value = f"{score:.3f}".replace(".", ",")
            cells.append(f"<td>{value}</td>")
            if is_reference:
                cells.append("<td>—</td>")
                continue
            delta = round(score - baseline[metric], 3)
            color = "gain" if delta > 0 else "loss" if delta < 0 else "neutral"
            value = (f"{delta:+.3f}" if delta else "0.000").replace(".", ",").replace("-", "−")
            cells.append(f'<td class="{color}">{value}</td>')
        rows.append(f"<tr{row_style}>{''.join(cells)}</tr>")
    return ('<div class="scroll"><table><thead><tr>' + "".join(columns) + "</tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def write_comparison_report(directory, *, reference, levels=("patient",)):
    """Generate the comparison HTML from summary CSVs and comparison figures."""
    directory = Path(directory)
    labels = {"patient": "Par patient", "image": "Par image"}
    levels = tuple(dict.fromkeys(levels))
    if not levels or not set(levels) <= labels.keys():
        raise ValueError("levels doit contenir patient et/ou image.")

    navigation = " ".join(f'<a href="#{level}">{labels[level]}</a>' for level in levels)
    sections = [
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Comparaison des benchmarks</title>',
        '<style>body{font:16px/1.5 system-ui,sans-serif;color:#17233c;background:#f4f6fa;margin:0}'
        'main{max-width:1180px;margin:auto;padding:2rem 1rem 3rem}h1,h2{line-height:1.15}'
        'h1{font-size:clamp(1.75rem,4vw,2.6rem);margin:.2em 0}nav a{display:inline-block;margin-right:1rem}'
        'section{background:white;border:1px solid #dfe5ef;border-radius:12px;padding:clamp(1rem,3vw,2rem);margin-top:1.5rem}'
        'section h2{margin-top:0}.scroll{overflow-x:auto}.scroll img{display:block;width:100%;height:auto}'
        'table{width:100%;min-width:610px;border-collapse:collapse;font-variant-numeric:tabular-nums}'
        'th,td{padding:.6rem .8rem;border-bottom:1px solid #dfe5ef;text-align:right}'
        'thead{background:#edf1f8}th:first-child{text-align:left;overflow-wrap:anywhere}'
        'tbody th{font-weight:550}.reference{background:#fff0df}.reference small{display:inline-block;color:#834313}'
        '.gain{color:#17643e;font-weight:650}.loss{color:#9e342b;font-weight:650}.neutral{color:#526079}'
        'details{margin-top:.8rem;border:1px solid #dfe5ef;border-radius:8px;padding:.65rem .85rem}'
        'summary{font-weight:650;cursor:pointer}details[open] summary{margin-bottom:.55rem}</style></head>',
        '<body><main><h1>Comparaison des benchmarks</h1>',
        f'<p>Modèle de référence <strong>{escape(reference)}</strong>. Les écarts en points de pourcentage '
        'sont calculés sur les mêmes observations. Un écart positif indique un score moyen supérieur.</p>',
        f'<nav aria-label="Niveaux de comparaison">{navigation}</nav>',
    ]
    for level in levels:
        summary = pd.read_csv(directory / f"summary_{level}.csv", dtype={"Expérience": str, "Métrique": str},
                              keep_default_na=False)
        names = summary["Expérience"].unique()
        if reference not in names:
            raise ValueError(f"Référence {reference!r} absente de summary_{level}.csv")
        count = summary["Effectif"].iloc[0]
        unit = "patient" if level == "patient" else "image"
        sections.extend((f'<section id="{level}"><h2>{labels[level]}</h2>',
                         f'<p>Les {len(names)} modèles ont été comparés sur {count} {unit}{"s" if count != 1 else ""}.</p>',
                         _comparison_table(summary, reference)))
        for filename, label, open_panel in [("differences", "Distribution des écarts appariés", " open"),
                                            ("distributions", "Distribution des scores", ""),
                                            ("extremes", "Minimum, maximum, moyenne et médiane", "")]:
            figure = (directory / f"{filename}_{level}.png").read_bytes()
            sections.append(f'<details{open_panel}><summary>{label}</summary>'
                            f'<div class="scroll">'
                            f'<div style="min-width:{max(700, 105 * len(names))}px">'
                            f'{_embedded_png(figure, label)}</div></div></details>')
        statistics = summary.apply(lambda column: pd.to_numeric(column, errors="raise")
                                   if column.name not in ("Expérience", "Métrique") else column)
        sections.append('<details><summary>Statistiques détaillées</summary><div class="scroll">'
                        + statistics.round(3).to_html(index=False, decimal=",", na_rep="—")
                        + '</div></details></section>')

    output = directory / "report.html"
    output.write_text("\n".join(sections + ["</main></body></html>"]), encoding="utf8")
    return output
