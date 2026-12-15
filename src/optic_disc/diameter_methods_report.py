from base64 import b64encode
from html import escape

import cv2
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle


METHODS = {"bbox": "Boîte YOLO", "eq": "Cercle équivalent"}
BLUE, ORANGE = "#2266cf", "#de6219"


def summarize(data, paired):
    rows = []
    best = paired[["bbox_abs", "eq_abs"]].min(axis=1)
    ties = paired.bbox_abs == paired.eq_abs

    for key, label in METHODS.items():
        error = paired[f"{key}_error"]
        absolute = error.abs()
        valid = data[f"{key}_px"].count()
        rows.append({
            "Méthode": label, "Valides": valid, "Échecs": len(data) - valid,
            "Biais": error.mean(), "MAE": absolute.mean(),
            "RMSE": np.sqrt((error ** 2).mean()), "Médiane": absolute.median(),
            "MAPE (%)": paired[f"{key}_ape"].mean(), "P95": absolute.quantile(.95),
            "Max": absolute.max(), "Victoires": ((absolute == best) & ~ties).sum(),
        })
    return pd.DataFrame(rows)


def save_figure(fig, path):
    fig.savefig(path, dpi=135, bbox_inches="tight")
    encoded = b64encode(path.read_bytes()).decode()
    return f'<img alt="{path.stem}" src="data:image/png;base64,{encoded}">'


def chart(title, xlabel, ylabel):
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    return fig, ax


def plots(data, paired, output):
    fig, ax = chart("Erreur absolue", "", "Écart à la référence (px)")
    boxes = ax.boxplot([paired.bbox_abs, paired.eq_abs], patch_artist=True,
                       medianprops={"color": "black"})
    ax.set_xticks([1, 2], METHODS.values())
    for box, color in zip(boxes["boxes"], [BLUE, ORANGE]):
        box.set_facecolor(color)
        box.set_alpha(.6)
    yield save_figure(fig, output / "absolute_errors.png")

    fig, ax = chart("Prédiction et annotation", "Hauteur annotée (px)", "Diamètre prédit (px)")
    for key, color in zip(METHODS, [BLUE, ORANGE]):
        ax.scatter(paired.ref_px, paired[f"{key}_px"], color=color, alpha=.7, label=METHODS[key])
    limits = paired[["ref_px", "bbox_px", "eq_px"]].to_numpy()
    bounds = [limits.min(), limits.max()]
    ax.plot(bounds, bounds, "k--", lw=1, label="Identité")
    ax.legend()
    yield save_figure(fig, output / "predicted_vs_reference.png")

    fig, ax = chart("Erreur signée", "Prédiction − hauteur annotée (px)", "Images")
    ax.hist([paired.bbox_error, paired.eq_error], bins=16, label=list(METHODS.values()),
            color=[BLUE, ORANGE])
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.legend()
    yield save_figure(fig, output / "signed_errors.png")

    fig, ax = chart("Effet de la forme sur les annotations",
                    "Diamètre équivalent annoté − hauteur annotée (px)", "Images")
    ax.hist(data.geometry_error, bins=16, color="#168679")
    ax.axvline(0, color="black", ls="--", lw=1)
    yield save_figure(fig, output / "geometry_analysis.png")


def gallery(paired, overlays, images, output):
    directory = output / "worst_cases"
    directory.mkdir(exist_ok=True)
    worst = paired[["bbox_abs", "eq_abs"]].max(axis=1).nlargest(10)

    for row in paired.loc[worst.index].itertuples():
        ref, pred, box, center = overlays[row.name]
        x1, y1, x2, y2 = box
        fig = Figure(figsize=(5, 5))
        ax = fig.subplots()
        ax.imshow(cv2.imread(str(images / row.name), cv2.IMREAD_GRAYSCALE), cmap="gray")
        ax.set_axis_off()
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, ec="#429aff", lw=2))
        for contour, color in [(ref, "#48ef93"), (pred, "#ff902c")]:
            ax.plot(*np.vstack([contour[:, 0], contour[0, 0]]).T, color=color, lw=1.5)
        ax.add_patch(Circle(center, row.eq_px / 2, fill=False, ec="white", ls="--"))
        image = save_figure(fig, directory / row.name)
        yield f"""<figure>{image}<figcaption><b>{escape(row.name)}</b> · Référence {row.ref_px:.0f} px
        <br>Boîte {row.bbox_px:.1f} ({row.bbox_error:+.1f}) · Cercle {row.eq_px:.1f}
        ({row.eq_error:+.1f})</figcaption></figure>"""


def write_report(results, overlays, images, output):
    output.mkdir(parents=True, exist_ok=True)
    data = results.copy()
    for key in METHODS:
        error = data[f"{key}_px"] - data.ref_px
        data[f"{key}_error"] = error
        data[f"{key}_abs"] = error.abs()
        data[f"{key}_ape"] = 100 * error.abs() / data.ref_px

    data["geometry_error"] = data.ref_eq_px - data.ref_px
    data["segmentation_error"] = data.eq_px - data.ref_eq_px
    data.to_csv(output / "per_image.csv", index=False)

    paired = data.dropna(subset=["bbox_px", "eq_px"])
    if paired.empty:
        raise ValueError("Aucune paire valide. Voir per_image.csv.")

    summary = summarize(data, paired)
    summary.to_csv(output / "summary.csv", index=False)
    table = summary.to_html(index=False, border=0, float_format="{:.2f}".format)
    charts = "".join(plots(data, paired, output))
    cases = "".join(gallery(paired, overlays, images, output))

    report = output / "report.html"
    report.write_text(f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Diamètre de la papille</title>
<style>
body{{max-width:1160px;margin:4% auto;padding:0 3%;background:#f3f6fa;color:#172d45;font:16px/1.55 system-ui}}
small{{color:#147365;font-weight:700;letter-spacing:2px}} h1,h2{{line-height:1.2}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:18px}}
img{{width:100%;border-radius:10px}} figure,table{{background:white;margin:0;border-radius:12px}}
figure{{padding:14px}} table{{width:100%;white-space:nowrap;font-size:14px}}
td,th{{padding:10px;text-align:right}} th{{background:#16334e;color:white}} td:first-child{{text-align:left}}
</style>
<small>OPTIC_DISC.PT · TEST INDÉPENDANT</small>
<h1>Diamètre vertical de la papille</h1>
<p>{len(paired)} paires valides sur {len(data)} images DONE. La référence est la hauteur
de la plus grande composante annotée (y max − y min). Le cercle a la même aire que la
plus grande composante prédite, avec D = 2√(A/π).</p>
<div style="overflow:auto">{table}</div>
<p>Erreurs en pixels sur les paires valides, sauf MAPE en %. Médiane, P95 et maximum portent sur
les erreurs absolues. Une victoire correspond à l’erreur absolue strictement la plus faible.
Un biais négatif indique une sous-estimation.</p>
<h2>Quelle part de l’écart vient de la forme ?</h2>
<p>Sur les paires valides, le biais du cercle ({paired.eq_error.mean():+.2f} px)
additionne l’écart entre cercle et hauteur sur l’annotation ({paired.geometry_error.mean():+.2f} px)
et l’effet de la segmentation sur le diamètre équivalent ({paired.segmentation_error.mean():+.2f} px).
Le graphique de forme utilise les {len(data)} annotations.</p>
<section>{charts}</section>
<h2>Les {min(10, len(paired))} plus grands écarts</h2>
<p>Classement par la plus grande erreur absolue des deux méthodes.
En vert, l’annotation. En bleu, la boîte YOLO. En orange, la segmentation.
Le cercle blanc en pointillés est centré sur le centroïde prédit.
Les erreurs signées figurent entre parenthèses, en pixels.</p>
<section>{cases}</section></html>""", encoding="utf-8")
    return report
