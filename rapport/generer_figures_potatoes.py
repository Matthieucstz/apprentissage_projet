"""Figures du rapport sur le Potatoes Dataset.

    cd apprentissage_projet
    py -3.11 rapport/generer_figures_potatoes.py

Lit outputs/index_fichiers.csv et outputs/decoupage.csv, recharge les deux modèles
retenus et écrit les figures dans rapport/images/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from donnees import CLASSES, Config, get_image, load_split, near_duplicates, dedup_exact, build_index
from entrainement_smallCNN import SmallCNN
from evaluate import make_eval_loader, predict_proba
from fineTunning import build_tl_model, IMG_SIZE_TL

OUT = ROOT / "rapport" / "images"
OUT.mkdir(parents=True, exist_ok=True)
cfg = Config()
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8C8C8C"]


def exemples():
    df = pd.read_csv(cfg.out_dir / "index_fichiers.csv")
    rng = np.random.default_rng(cfg.seed)
    fig, axes = plt.subplots(len(CLASSES), 8, figsize=(8 * 1.2, len(CLASSES) * 1.35))
    for r, c in enumerate(CLASSES):
        paths = rng.choice(df[df.classe == c].path, 8, replace=False)
        for k, p in enumerate(paths):
            axes[r, k].imshow(get_image(p))
            axes[r, k].axis("off")
        axes[r, 0].set_title(c, loc="left", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "exemples_potatoes.png", dpi=130)
    plt.close(fig)


def repartition():
    df = pd.read_csv(cfg.out_dir / "index_fichiers.csv")
    uniq = pd.read_csv(cfg.split_csv)
    off = df.classe.value_counts().reindex(CLASSES)
    md5 = uniq.classe.value_counts().reindex(CLASSES)
    obj = uniq.drop_duplicates("groupe").classe.value_counts().reindex(CLASSES)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(CLASSES))
    w = 0.27
    for k, (s, lab) in enumerate([(off, "fichiers"), (md5, "images uniques (MD5)"), (obj, "objets (MD5 + pHash)")]):
        b = ax[0].bar(x + (k - 1) * w, s.values, w, label=lab)
        ax[0].bar_label(b, fontsize=7)
    ax[0].set_xticks(x, CLASSES)
    ax[0].set_title("Effectifs avant et après déduplication")
    ax[0].legend(fontsize=8)

    ct = pd.crosstab(uniq.split, uniq.classe).loc[["train", "val", "test"], CLASSES]
    prop = ct.div(ct.sum(1), axis=0)
    left = np.zeros(3)
    for c, col in zip(CLASSES, COLORS):
        ax[1].barh(prop.index, prop[c], left=left, label=c, color=col)
        for i, (v, n) in enumerate(zip(prop[c], ct[c])):
            if v > 0.04:
                ax[1].text(left[i] + v / 2, i, str(n), ha="center", va="center", fontsize=8, color="white")
        left += prop[c].values
    ax[1].invert_yaxis()
    ax[1].set_yticks(range(3), [f"{s} ({n})" for s, n in zip(ct.index, ct.sum(1))])
    ax[1].set_xlim(0, 1)
    ax[1].set_title("Répartition des images uniques par ensemble")
    ax[1].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    fig.savefig(OUT / "repartition_potatoes.png", dpi=130)
    plt.close(fig)


def f1_par_classe():
    _, _, _, test_df = load_split(cfg)
    small = SmallCNN()
    small.load_state_dict(torch.load(cfg.models_dir / "SmallCNN.pt", map_location="cpu", weights_only=True))
    res = build_tl_model("resnet18", pretrained=False)
    res.load_state_dict(torch.load(cfg.models_dir / "resnet18.pt", map_location="cpu", weights_only=True))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = {}
    for name, m, size in [("SmallCNN", small, cfg.img_size), ("ResNet-18", res, IMG_SIZE_TL)]:
        y, p = predict_proba(m, make_eval_loader(test_df, size), dev)
        scores[name] = f1_score(y, p.argmax(1), average=None, labels=range(len(CLASSES)))
    print("F1 par classe (test) :", {k: v.round(3).tolist() for k, v in scores.items()})

    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(CLASSES))
    for k, (name, v) in enumerate(scores.items()):
        b = ax.bar(x + (k - 0.5) * 0.38, v, 0.38, label=name)
        ax.bar_label(b, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score par classe sur le test (205 images)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT / "f1_par_classe_potatoes.png", dpi=130)
    plt.close(fig)


def stats_quasi_doublons():
    uniq = dedup_exact(build_index(next(cfg.data_dir.rglob("*.bmp")).parents[2]))
    _, same, conflicts = near_duplicates(uniq, cfg.phash_threshold)
    print(f"pHash <= {cfg.phash_threshold} : {len(same)} paires fusionnées, {len(conflicts)} paires entre classes différentes")


if __name__ == "__main__":
    exemples()
    repartition()
    f1_par_classe()
    stats_quasi_doublons()
