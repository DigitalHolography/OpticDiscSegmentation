import cv2
import matplotlib.pyplot as plt
import numpy as np

def learning_figures(histories, training_history, common_epochs, extra_losses=False):
    folds = list(histories)
    colors = {f: plt.get_cmap("tab10")((f - 1) % 10) for f in folds}
    training_figures = {}
    def plot_folds(ax, metric, title, ylabel, bounded=False):
        for fold, h in histories.items():
            ax.plot(h.index, h[metric], color=colors[fold], lw=1.2, alpha=.65, label=f'Fold {fold}')
        values = np.stack([h.loc[common_epochs, metric].to_numpy() for h in histories.values()])
        mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
        ax.plot(common_epochs, mean, color='black', ls='--', lw=2.3, label=f'Moyenne ({len(histories)} folds)')
        ax.fill_between(common_epochs, mean - std, mean + std, color='gray', alpha=.15, label='± 1 écart-type')
        ax.axvline(common_epochs[-1], color='gray', ls=':', lw=1)
        ax.set(xlabel='Époque', ylabel=ylabel, title=title)
        if bounded:
            ax.set_ylim(0, 1.02)
        ax.grid(alpha=.2)

    def finish_figure(fig, name):
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9)
        fig.tight_layout(rect=(0, .14, 1, 1))
        training_figures[name] = fig
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in zip(axes, ['metrics/mAP50-95(M)', 'metrics/mAP50(M)'],
                                ['mAP50–95 des masques', 'mAP50 des masques']):
        plot_folds(ax, metric, title, 'mAP', bounded=True)
    finish_figure(fig, 'training_mask_map')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    plot_folds(axes[0], 'train/seg_loss', 'Segmentation — entraînement', 'Loss')
    plot_folds(axes[1], 'val/seg_loss', 'Segmentation — validation', 'Loss')
    finish_figure(fig, 'training_segmentation_losses')

    fig, ax = plt.subplots(figsize=(9, 4))
    for metric, label, color, style in [('train/seg_loss', 'Entraînement', 'tab:blue', '-'),
                                         ('val/seg_loss', 'Validation', 'tab:orange', '--')]:
        values = np.stack([h.loc[common_epochs, metric].to_numpy() for h in histories.values()])
        mean, std = values.mean(0), values.std(0, ddof=1)
        ax.plot(common_epochs, mean, label=label, color=color, ls=style, lw=2)
        ax.fill_between(common_epochs, mean-std, mean+std, color=color, alpha=.12)
    ax.set(xlabel='Époque', ylabel='Loss', title='Segmentation : moyennes des folds ± écart-type')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    training_figures['training_segmentation_mean_comparison'] = fig
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in zip(axes, ['metrics/precision(M)', 'metrics/recall(M)'],
                                ['Précision des masques', 'Rappel des masques']):
        plot_folds(ax, metric, title, 'Score', bounded=True)
    finish_figure(fig, 'training_precision_recall')

    lr_columns = [c for c in training_history.columns if c.startswith('lr/')]
    identical_lr = all(np.allclose(h[c], h['lr/pg0']) for h in histories.values() for c in lr_columns)
    if identical_lr:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_folds(ax, 'lr/pg0', 'Taux d’apprentissage — groupes identiques', 'Taux')
    else:
        fig, axes = plt.subplots(1, len(lr_columns), figsize=(6*len(lr_columns), 5), squeeze=False)
        for ax, metric in zip(axes[0], lr_columns):
            plot_folds(ax, metric, metric, 'Taux')
    finish_figure(fig, 'training_learning_rate')

    losses = ['box_loss', 'cls_loss']
    if extra_losses:
        losses += [loss for loss in ['l1_loss', 'dfl_loss', 'sem_loss']
                   if all(f'train/{loss}' in h.columns and f'val/{loss}' in h.columns for h in histories.values())]
    for loss in losses:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, split in zip(axes, ['train', 'val']):
            metric = f'{split}/{loss}'
            if all((h[metric] == 0).all() for h in histories.values()):
                ax.text(.5, .5, 'Toujours nulle : non informative', ha='center', transform=ax.transAxes)
                ax.set_title(metric)
            else:
                plot_folds(ax, metric, metric, 'Loss')
        finish_figure(fig, f'training_{loss}')
    return training_figures

def distribution_figures(per_image, per_patient, folds):
    colors = {f: plt.get_cmap("tab10")((f - 1) % 10) for f in folds}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric, title, factor in zip(axes.flat,
            ['dice', 'iou', 'area_error_signed', 'center_distance_normalized'],
            ['Dice par image', 'IoU par image', 'Erreur relative de surface (%)',
             'Distance du centre / diamètre équivalent (%)'], [1, 1, 100, 100]):
        groups = [factor * per_image.loc[per_image.fold == f, metric].dropna().to_numpy() for f in folds]
        boxes = ax.boxplot(groups, patch_artist=True)
        for f, box, values in zip(folds, boxes['boxes'], groups):
            box.set_facecolor(colors[f]); box.set_alpha(.2)
            ax.scatter(f + np.linspace(-.1, .1, len(values)), values,
                       color=colors[f], s=22, alpha=.8)
        ax.set(xlabel='Fold', title=title)
        ax.grid(axis='y', alpha=.25)
        if metric in ['dice', 'iou']:
            ax.set_ylim(-.03, 1.03)
        elif metric == 'area_error_signed':
            ax.axhline(0, color='black', lw=1)
    fig.tight_layout()
    summary_figure = fig

    # Complement the image-level distributions with one observation per patient.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric, title, factor in zip(axes.flat,
            ['dice', 'iou', 'area_error_signed', 'center_distance_normalized'],
            ['Dice moyen par patient', 'IoU moyenne par patient',
             'Erreur relative de surface moyenne par patient (%)',
             'Distance du centre / diamètre équivalent moyenne par patient (%)'],
            [1, 1, 100, 100]):
        groups = [factor * per_patient.loc[per_patient.fold == f, metric].dropna().to_numpy()
                  for f in folds]
        boxes = ax.boxplot(groups, patch_artist=True)
        for f, box, values in zip(folds, boxes['boxes'], groups):
            box.set_facecolor(colors[f]); box.set_alpha(.2)
            ax.scatter(f + np.linspace(-.1, .1, len(values)), values,
                       color=colors[f], s=22, alpha=.8)
        ax.set(xlabel='Fold', title=title)
        ax.grid(axis='y', alpha=.25)
        if metric in ['dice', 'iou']:
            ax.set_ylim(-.03, 1.03)
        elif metric == 'area_error_signed':
            ax.axhline(0, color='black', lw=1)
    fig.tight_layout()
    patient_summary_figure = fig
    return summary_figure, patient_summary_figure

def galleries(per_image, image_paths, reference_masks, predicted_masks, show_all):
    def gallery(frame, title):
        fig, axes = plt.subplots(len(frame), 2, figsize=(11, 4 * len(frame)), squeeze=False)
        for axes_row, row in zip(axes, frame.itertuples()):
            image = cv2.cvtColor(cv2.imread(str(image_paths[row.NAME])), cv2.COLOR_BGR2RGB)
            ref, pred = reference_masks[row.NAME], predicted_masks[row.NAME]
            for ax in axes_row:
                ax.imshow(image, origin='upper')
                ax.contour(np.arange(-1, ref.shape[1] + 1),
                           np.arange(-1, ref.shape[0] + 1),
                           np.pad(ref.astype(float), 1), levels=[.5],
                           colors='lime', linewidths=1)
                ax.set_xlim(-.5, ref.shape[1]-.5); ax.set_ylim(ref.shape[0]-.5, -.5)
                ax.axis('off')
            if pred.any():
                # Padding keeps contours visible when a mask touches an image border.
                axes_row[1].contour(np.arange(-1, pred.shape[1] + 1),
                                    np.arange(-1, pred.shape[0] + 1),
                                    np.pad(pred.astype(float), 1), levels=[.5],
                                    colors='magenta', linewidths=1)
            axes_row[0].set_title(f'{row.NAME} — patient {row.PATIENT}, œil {row.SIDE}, fold {row.fold}')
            axes_row[1].set_title(f'Dice {row.dice:.3f} | IoU {row.iou:.3f} | conf {row.confidence:.3f} | n={row.n_predictions}')
        fig.suptitle(title, y=1.002)
        fig.tight_layout()
        return fig

    ordered = per_image.sort_values(['dice', 'NAME']).reset_index(drop=True)
    gallery_figures = []
    # Small batches keep figures readable and avoid excessively tall images.
    for start in range(0, min(10, len(ordered)), 5):
        gallery_figures.append((f'worst_{start+1:02d}', gallery(ordered.iloc[start:start+5], f'Plus faibles Dice — rangs {start+1} à {min(start+5, len(ordered), 10)}')))
    mid = len(ordered) // 2
    gallery_figures.append(('median', gallery(ordered.iloc[max(0, mid-1):mid+2], 'Exemples autour de la médiane')))
    gallery_figures.append(('best', gallery(ordered.tail(3), 'Trois meilleurs Dice')))
    if show_all:
        for start in range(0, len(per_image), 5):
            fig = gallery(per_image.iloc[start:start+5], f'Toutes les images — lot {start//5+1}')
            gallery_figures.append((f"all_{start+1:02d}", fig))
    return gallery_figures


def comparison_figures(scores, deltas, names, reference, levels, metrics, output):
    def panels(labels):
        fig, axes = plt.subplots(1, 2, figsize=(max(12, 1.9 * len(labels)), 5), layout="constrained")
        for ax in axes:
            ax.set_xticks(range(1, len(labels) + 1), labels, rotation=28, ha="right")
            ax.grid(axis="y", alpha=0.25)
            for tick, label in zip(ax.get_xticklabels(), labels):
                if label == reference:
                    tick.set_color("#bc5700")
                    tick.set_fontweight("bold")
        return fig, axes


    def color(name):
        return "#bc5700" if name == reference else "#2166ac"


    for level in levels:
        fig, axes = panels(names)
        for ax, (metric, label) in zip(axes, metrics.items()):
            for x, name in enumerate(names, 1):
                values = 100 * scores[level][name][metric]
                ax.vlines(x, values.min(), values.max(), color=color(name), linewidth=2)
                ax.scatter([x, x], [values.min(), values.max()], marker="_", color=color(name), s=85)
                ax.scatter(x - 0.07, values.mean(), color=color(name), marker="o", label="Moyenne" if x == 1 else None)
                ax.scatter(x + 0.07, values.median(), facecolors="white", edgecolors=color(name),
                           marker="D", label="Médiane" if x == 1 else None)
            ax.set(title=label, ylabel="Score (%)", xlim=(0.5, len(names) + 0.5))
            ax.legend()
        fig.suptitle(f"Scores extrêmes et tendance centrale par {level}")
        fig.savefig(output / f"extremes_{level}.png")
        plt.close(fig)
    def plot_distributions(frames, labels, title, ylabel, *, zero_line=False):
        fig, axes = panels(labels)
        rng = np.random.default_rng(42)
        for ax, (metric, label) in zip(axes, metrics.items()):
            groups = [100 * frames[name][metric].to_numpy() for name in labels]
            boxes = ax.boxplot(groups, patch_artist=True, showfliers=False, manage_ticks=False,
                               medianprops={"color": "black"})
            for x, (name, values, box) in enumerate(zip(labels, groups, boxes["boxes"]), 1):
                box.set_facecolor(color(name))
                box.set_alpha(0.18)
                ax.scatter(x + rng.uniform(-0.14, 0.14, len(values)), values,
                           s=16, color=color(name), alpha=0.65, zorder=3)
            if zero_line:
                ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.set(title=label, ylabel=ylabel, xlim=(0.5, len(labels) + 0.5))
        fig.suptitle(title)
        return fig



    for level in levels:
        fig = plot_distributions(scores[level], names, f"Distribution par {level}", "Score (%)")
        fig.savefig(output / f"distributions_{level}.png")
        plt.close(fig)
        fig = plot_distributions(deltas[level], list(deltas[level]), f"Écarts par {level} face à {reference}",
                                 "Écart (points de pourcentage)", zero_line=True)
        fig.savefig(output / f"differences_{level}.png")
        plt.close(fig)
