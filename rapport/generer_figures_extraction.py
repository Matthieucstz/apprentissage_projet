""" Génère les figures de la partie Extraction du rapport à partir des dossiers de résultats """
import base64
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import PercentFormatter

base_path = os.path.dirname(os.path.abspath(__file__))
results_path = os.path.join(base_path, "..", "results")
assets_path = os.path.join(base_path, "TP1", "assets")

# (dossier de résultats, fichier de sortie, label smoothing utilisé)
runs = [("2026-11-02_17h43min52sec", "extraction_sans_regul_40.png", False),
        ("2026-11-02_17h35min44sec", "extraction_sans_regul_12.png", False),
        ("2026-11-02_16h08min24sec", "extraction_regul_12.png", True),
        ("2026-11-02_16h16min17sec", "extraction_regul_40.png", True),
        ("2026-10-29_20h05min50sec", "extraction_60.png", False)]

classes = ["carton", "verre", "métal", "papier", "plastique", "déchet"]
train_color, valid_color = "#2a78d6", "#eb6834"
ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
cell_cmap = LinearSegmentedColormap.from_list("bleu", ["#f4f8fd", "#9ec5f4", "#2a78d6", "#104281"])

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7.5, "axes.edgecolor": muted,
                     "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def read_curves(run, name):
    """ Extrait les courbes Train et Validation d'un graphique Plotly enregistré en HTML """
    with open(os.path.join(results_path, run, name + ".html"), encoding="utf-8") as html_file:
        html = html_file.read()
    traces = json.loads(re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*(\[.*?\]),\s*\{', html, re.S).group(1))
    curves = {}
    for trace in traces:
        y = trace["y"]
        if isinstance(y, dict):
            y = np.frombuffer(base64.b64decode(y["bdata"]), dtype=np.dtype(y["dtype"]))
        curves[trace["name"]] = np.array(y, dtype=float)
    return curves


def read_confusion(run):
    """ Lit la matrice de confusion de test écrite dans le fichier de résultats """
    with open(os.path.join(results_path, run, "Results_EfficientNet-B3.txt"), encoding="utf-8", errors="replace") as txt_file:
        text = txt_file.read()
    rows = re.search(r"\[\[.*?\]\]", text, re.S).group(0)
    return np.array([[int(value) for value in re.findall(r"\d+", row)] for row in rows.split("\n")])


def plot_curves(ax, curves, title, y_limits, value_format):
    """ Trace une métrique en entraînement et en validation, avec la valeur finale en bout de courbe """
    epochs = np.arange(1, len(curves["Train"]) + 1)
    for name, color, label in (("Train", train_color, "Entraînement"), ("Validation", valid_color, "Validation")):
        ax.plot(epochs, curves[name], color=color, linewidth=1.4, label=label, solid_capstyle="round")
        ax.annotate(value_format.format(curves[name][-1]), (epochs[-1], curves[name][-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=ink, fontsize=7)
    ax.set_title(title, loc="left", color=ink, fontsize=8, fontweight="bold")
    ax.set_xlabel("Époque")
    ax.set_ylim(*y_limits)
    ax.set_xlim(1, epochs[-1] * 1.16)
    ax.grid(axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_confusion(ax, matrix):
    """ Trace la matrice de confusion : l'échelle en racine carrée garde les petites erreurs visibles """
    ax.imshow(matrix, cmap=cell_cmap, norm=PowerNorm(0.5, vmin=0, vmax=matrix.max()))
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if value >= 30 else (ink if value > 0 else "#a3a29c")
        ax.text(column, row, str(value), ha="center", va="center", color=color, fontsize=7,
                fontweight="bold" if row == column else "normal")
    ax.set_xticks(range(6), classes, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(6), classes, fontsize=6.5)
    ax.set_xticks(np.arange(-0.5, 6), minor=True)
    ax.set_yticks(np.arange(-0.5, 6), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Confusion (test)", loc="left", color=ink, fontsize=8, fontweight="bold")
    ax.set_ylabel("Classe réelle")
    ax.set_xlabel("Classe prédite")


# Plancher de la perte avec label smoothing : entropie de la cible lissée (0.9 + 0.1/6, puis 0.1/6 x 5)
smoothed = np.array([0.9 + 0.1 / 6] + [0.1 / 6] * 5)
smoothing_floor = -(smoothed * np.log(smoothed)).sum()

for run, output_name, label_smoothing in runs:
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 2.35), width_ratios=[1, 1, 0.92], layout="constrained")
    figure.set_facecolor("white")

    loss = read_curves(run, "Loss")
    plot_curves(axes[0], loss, "Perte", (0, 1.15), "{:.2f}")
    plot_curves(axes[1], read_curves(run, "Accuracy"), "Exactitude", (0.7, 1.0), "{:.1%}")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    plot_confusion(axes[2], read_confusion(run))

    if label_smoothing :
        axes[0].axhline(smoothing_floor, color=muted, linewidth=0.8, linestyle=(0, (3, 2)))
        axes[0].text(1.3, smoothing_floor - 0.03, f"plancher du lissage : {smoothing_floor:.2f}", va="top", color=muted, fontsize=6.5)

    # Sur 60 époques, on signale le minimum de la perte de validation, à partir duquel elle remonte
    if len(loss["Validation"]) == 60 :
        best = loss["Validation"].argmin()
        axes[0].plot(best + 1, loss["Validation"][best], "o", markersize=4, markerfacecolor=valid_color, markeredgecolor="white", markeredgewidth=0.8)
        axes[0].annotate(f"minimum : {loss['Validation'][best]:.2f} (époque {best + 1})", (best + 1, loss["Validation"][best]),
                         xytext=(6, 0.72), textcoords="data", color=ink, fontsize=6.5,
                         arrowprops=dict(arrowstyle="-", color=muted, linewidth=0.6, shrinkB=3))

    axes[0].legend(frameon=False, loc="upper right", fontsize=6.5, handlelength=1.4)
    figure.savefig(os.path.join(assets_path, output_name), dpi=300)
    plt.close(figure)
    print(output_name, "OK")
