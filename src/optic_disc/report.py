import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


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

    def picture(data, label):
        encoded = base64.b64encode(data).decode("ascii")
        return f'<img alt="{escape(label)}" src="data:image/png;base64,{encoded}">'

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
    sections.append(picture(buffer.getvalue(), "Moyenne et écart-type aux époques communes"))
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
            sections.append(f"<details><summary>{escape(path.stem)}</summary>{picture(path.read_bytes(), path.stem)}</details>")
    output = directory / "report.html"
    output.write_text("\n".join(sections + ["</html>"]), encoding="utf8")
    return output
