import argparse
import copy
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as T

from donnees import (CLASSES, IMAGENET_MEAN, IMAGENET_STD, Config, PotatoDataset, get_device, load_split,
                     seed_everything)
from evaluate import evaluate, make_eval_loader, predict_proba, summary

#    python entrainement_smallCNN.py       entraîne puis évalue sur val
#    python entrainement_smallCNN.py cv    validation croisée

warnings.filterwarnings("ignore", category=FutureWarning)

NAME = "SmallCNN"


class SmallCNN(nn.Module):
    """4 blocs convolution + pooling, adapté aux images 50x50 (entrée 64x64)."""

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def class_weights(frame):
    """Poids de la perte : inverse de la fréquence de chaque classe."""
    counts = frame.y.value_counts().reindex(range(len(CLASSES)), fill_value=0).values
    return torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)


class Rot90:

    def __call__(self, x):
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def train_transform(size):
    return T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Resize((size, size), antialias=True),
                      T.RandomHorizontalFlip(), T.RandomVerticalFlip(), Rot90(),
                      T.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                      T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
                      T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def make_train_loader(frame, cfg):
    return DataLoader(PotatoDataset(frame, train_transform(cfg.img_size)), batch_size=cfg.batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(cfg.seed))


# ------------------------------------------------------------------ Boucle d'entraînement
def fit(model, train_loader, val_loader, cfg, weights, name=NAME, verbose=True):
    """AdamW + OneCycle. Garde l'état du meilleur F1 macro de validation. Renvoie (modèle, historique)."""
    device = get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(train_loader))
    hist = {"loss_train": [], "loss_val": [], "f1_train": [], "f1_val": []}
    best = {"f1": -1.0, "state": None, "epoch": 0}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tl, tp, ty = 0.0, [], []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            tp.append(out.argmax(1).cpu())
            ty.append(y.cpu())
        yv, pv = predict_proba(model, val_loader, device)
        lv = criterion(torch.log(torch.tensor(pv).clamp_min(1e-8)).to(device), torch.tensor(yv).to(device)).item()
        f1t = f1_score(torch.cat(ty), torch.cat(tp), average="macro")
        f1v = f1_score(yv, pv.argmax(1), average="macro")
        for k, v in zip(hist, [tl / len(train_loader.dataset), lv, f1t, f1v]):
            hist[k].append(float(v))
        if f1v > best["f1"]:
            best = {"f1": f1v, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"[{name}] époque {epoch:3d}  perte {hist['loss_train'][-1]:.3f}/{lv:.3f}  F1 {f1t:.3f}/{f1v:.3f}")
        if epoch - best["epoch"] >= cfg.patience:
            print(f"[{name}] arrêt anticipé à l'époque {epoch}")
            break
    model.load_state_dict(best["state"])
    hist["best_epoch"] = best["epoch"]
    print(f"[{name}] meilleur F1 macro val = {best['f1']:.3f} (époque {best['epoch']})")
    return model, hist


def train_small_cnn(train_df, val_df, cfg, name=NAME, verbose=True, seed=None):
    seed_everything(cfg.seed if seed is None else seed)
    return fit(SmallCNN(), make_train_loader(train_df, cfg), make_eval_loader(val_df, cfg.img_size), cfg,
               class_weights(train_df), name=name, verbose=verbose)


# ------------------------------------------------------------------ Sauvegarde
def save_history_plot(hist, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(hist["loss_train"], label="train"); ax[0].plot(hist["loss_val"], label="val"); ax[0].set_title(f"{NAME} : perte")
    ax[1].plot(hist["f1_train"], label="train"); ax[1].plot(hist["f1_val"], label="val"); ax[1].set_title(f"{NAME} : F1 macro")
    for a in ax:
        a.legend(); a.set_xlabel("époque")
    plt.tight_layout()
    fig.savefig(cfg.figures_dir / f"courbes_{NAME}.png", dpi=110)
    plt.close(fig)


def save_network(model, hist, cfg):
    """Poids (.pt) pour réentraîner, TorchScript (.ts.pt) et ONNX (.onnx) pour l'inférence."""
    model = model.to("cpu").eval()
    torch.save(model.state_dict(), cfg.models_dir / f"{NAME}.pt")
    example = torch.randn(1, 3, cfg.img_size, cfg.img_size)
    torch.jit.trace(model, example).save(str(cfg.models_dir / f"{NAME}.ts.pt"))
    onnx_file = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, example, str(cfg.models_dir / f"{NAME}.onnx"), input_names=["image"],
                              output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
        onnx_file = f"{NAME}.onnx"
    except Exception as e:
        print("Export ONNX ignoré :", e)
    registry = {NAME: {"type": "torch", "fichier": f"{NAME}.ts.pt", "onnx": onnx_file, "img_size": cfg.img_size,
                       "f1_val": max(hist["f1_val"]), "meilleure_epoque": hist["best_epoch"]}}
    (cfg.models_dir / "modeles.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")


# ------------------------------------------------------------------ Entraînement complet
def train_and_save(cfg):
    cfg.ensure_dirs()
    print("Calcul sur :", get_device())
    _, train_df, val_df, _ = load_split(cfg)
    print({"train": len(train_df), "val": len(val_df)})
    print("Poids de la perte :", dict(zip(CLASSES, class_weights(train_df).numpy().round(2))))

    print(f"\n--- Entraînement : {NAME} ---")
    t0 = time.time()
    model, hist = train_small_cnn(train_df, val_df, cfg)
    print(f"Durée : {time.time() - t0:.0f} s")
    save_history_plot(hist, cfg)
    save_network(model, hist, cfg)
    return model


# ------------------------------------------------------------------ Validation croisée
def cross_validate(cfg):
    """Réentraîne le petit CNN sur cfg.cv_folds découpages (par objet)."""
    cfg.ensure_dirs()
    uniq = load_split(cfg)[0]
    groups = uniq.drop_duplicates("groupe")[["groupe", "classe"]].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    rows = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(groups, groups.classe)):
        rest = groups.iloc[tr_idx]
        tr_g, va_g = train_test_split(rest, test_size=0.15, stratify=rest.classe, random_state=cfg.seed + fold)
        f_tr, f_va, f_te = (uniq[uniq.groupe.isin(set(g.groupe))] for g in (tr_g, va_g, groups.iloc[te_idx]))
        model, _ = train_small_cnn(f_tr, f_va, cfg, name=f"{NAME} pli {fold + 1}", verbose=False,
                                   seed=cfg.seed + fold)
        yt, pt = predict_proba(model, make_eval_loader(f_te, cfg.img_size), get_device())
        rows.append({"pli": fold + 1, **summary(yt, pt.argmax(1))})
    cv = pd.DataFrame(rows)
    cv.to_csv(cfg.out_dir / "validation_croisee.csv", index=False)
    print("\nValidation croisée (moyenne et écart-type) :")
    print(cv.drop(columns="pli").agg(["mean", "std"]).T.round(3))
    return cv


# ------------------------------------------------------------------ Point d'entrée
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entraînement du SmallCNN")
    p.add_argument("action", nargs="?", choices=["train", "cv"], default="train",
                   help="train : entraîne puis évalue sur val ; cv : validation croisée")
    args = p.parse_args()
    cfg = Config()
    if args.action == "train":
        train_and_save(cfg)
        evaluate(SmallCNN(), cfg, "val")
    else:
        cross_validate(cfg)
