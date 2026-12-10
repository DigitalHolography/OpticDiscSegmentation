import base64
from html import escape
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
import pandas as pd

from .diameter import METHODS


def save_diameter_figure(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    available = summary[summary.cohort.eq("available")]
    labels = [f"{row.run}\n{METHODS[row.method]}" for row in available.itertuples()]
    positions = np.arange(len(labels))
    axes[0].set(ylabel="MAE par patient (px)", title="Erreur de diamètre vertical")
    for cohort, offset, label in [("available", -0.12, "Mesures valides par méthode"),
                                  ("common", 0.12, "Vues communes aux six méthodes")]:
        rows = summary[summary.cohort.eq(cohort)]
        points = axes[0].plot(positions + offset, rows.mae_px, "o", label=label)
        axes[0].vlines(positions + offset, rows.mae_ci95_low, rows.mae_ci95_high, color=points[0].get_color())
    axes[0].legend(fontsize=8)
    axes[1].bar(positions, 100 * available.coverage)
    axes[1].set(ylabel="Vues avec diamètre valide (%)", title="Disponibilité", ylim=(0, 105))
    for ax in axes:
        ax.set_xticks(positions, labels, fontsize=8, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_overlay(path, image_path, ref_contour, ref_px, overlays):
    rgb = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, len(overlays), figsize=(10, 5), layout="constrained")

    def draw_contour(ax, contour, color, label):
        points = contour[:, 0]
        x, y = np.vstack((points, points[0])).T
        ax.plot(x, y, color=color, linewidth=1.2, label=label)

    for ax, (run, geometry) in zip(axes, overlays.items()):
        ax.imshow(rgb)
        draw_contour(ax, ref_contour, "#82ec73", "Référence")
        if geometry["contour"] is not None:
            draw_contour(ax, geometry["contour"], "#64ddfc", METHODS["mask"])
        if geometry["box"] is not None:
            x1, y1, x2, y2 = geometry["box"]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#ffbd6b",
                                   label=METHODS["bbox"]))
        if geometry["ellipse"] is not None:
            center, (width, height), angle = geometry["ellipse"]
            ax.add_patch(Ellipse(center, width, height, angle=angle, fill=False, edgecolor="#ee92ee",
                                 label=METHODS["ellipse"]))
        diameters = [f"{METHODS[key]} {value:.1f} px" if np.isfinite(value) else f"{METHODS[key]} indisponible"
                     for key, value in geometry["diameters"].items()]
        ax.set_title(f"{run}\n" + " | ".join(diameters), fontsize=9)
        ax.legend(loc="lower left", fontsize=7)
        ax.set_axis_off()
    fig.suptitle(f"Référence {ref_px:g} px")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_diameter_report(directory):
    """Regenerate the self-contained HTML from the exported diameter comparison."""
    directory = Path(directory)
    config = json.loads((directory / "diameter_config.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(directory / "summary.csv")
    paired = pd.read_csv(directory / "paired_differences.csv")
    status = pd.read_csv(directory / "status_by_fold.csv")
    for frame in (summary, status):
        frame["method"] = frame.method.map(METHODS)
    for column in ("method_a", "method_b"):
        paired[column] = paired[column].map(METHODS)

    def picture(path, label):
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<img alt="{escape(label)}" src="data:image/png;base64,{encoded}">'

    def table(frame):
        return frame.round(4).to_html(index=False, na_rep="—")

    names = escape(" et ".join(config["runs"]))
    sections = [
        '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Diamètre vertical de la papille</title>',
        '<style>body{font:16px system-ui;max-width:1180px;margin:2.5rem auto;padding:0 1rem}'
        'img{max-width:100%;height:auto}.table{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap}'
        'th,td{padding:.35rem .65rem;text-align:right;border-bottom:1px solid #ddd}summary{cursor:pointer}</style>',
        f'<h1>Diamètre vertical de la papille</h1><p>{names} · confiance ≥ {config["confidence"]:g} '
        f'· diamètre physique supposé {config["reference_diameter_um"]:g} µm.</p>',
        '<p>La hauteur du masque est yₘₐₓ−yₘᵢₙ sur sa plus grande composante en pixels natifs. '
        'La boîte est mesurée par y₂−y₁ et l’ellipse par son étendue verticale après rotation. '
        'L’échelle divise le diamètre physique supposé par le diamètre estimé en pixels.</p>',
        picture(directory / "diameter_comparison.png", "Erreur absolue du diamètre et taux de mesures valides"),
        '<h2>Vues communes aux six configurations</h2><p>Chaque patient a le même poids après moyenne '
        'de ses vues. Les intervalles à 95 % rééchantillonnent les patients.</p>',
        '<div class="table">' + table(summary[summary.cohort.eq("common")].drop(columns="cohort")) + '</div>',
        '<h2>Mesures disponibles par configuration</h2>',
        '<div class="table">' + table(summary[summary.cohort.eq("available")].drop(columns="cohort")) + '</div>',
        '<h2>Différences appariées</h2><p>Les écarts de MAE B − A sont calculés sur les vues valides dans '
        'les deux configurations de chaque paire. Un écart négatif favorise B.</p>',
        '<div class="table">' + table(paired) + '</div>',
        '<details><summary>Disponibilité par fold</summary><div class="table">' + table(status) + '</div></details>',
    ]
    for index, path in enumerate(sorted(directory.glob("overlay_*.png")), 1):
        label = f"Superposition {index}"
        sections.append(f"<details><summary>{label}</summary>{picture(path, label)}</details>")
    report = directory / "report.html"
    report.write_text("\n".join(sections + ["</html>"]), encoding="utf-8")
    return report
