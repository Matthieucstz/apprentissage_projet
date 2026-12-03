import argparse
import json
import time
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from torchvision import models

from donnees import CLASSES, Config, get_device, load_split, seed_everything
from entrainement_smallCNN import class_weights, fit, make_train_loader
from evaluate import make_eval_loader, predict_proba, summary

warnings.filterwarnings("ignore", category=FutureWarning)

TL_CTORS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
}

DEFAULT_ARCH = "resnet18"
IMG_SIZE_TL = 128
FREEZE_EPOCHS = 3
EPOCHS_TL = 25
LR_HEAD = 1e-3
LR_TL = 2e-4


def tl_config(cfg):
    return replace(cfg, img_size=IMG_SIZE_TL, epochs=EPOCHS_TL, lr=LR_TL)


def build_tl_model(arch, pretrained=True):
    ctor, weights = TL_CTORS[arch]
    try:
        m = ctor(weights=weights if pretrained else None)
    except Exception as e:
        print(f"ATTENTION : poids pré-entraînés indisponibles ({type(e).__name__}), entraînement depuis zéro.")
        m = ctor(weights=None)
    if arch == "resnet18":
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m


def head_of(model, arch):
    return model.fc if arch == "resnet18" else model.classifier[-1]


def set_backbone_trainable(model, arch, trainable):
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_of(model, arch).parameters():
        p.requires_grad = True


def train_tl(arch, train_df, val_df, cfg, name=None, verbose=True, seed=None):
    seed = cfg.seed if seed is None else seed
    seed_everything(seed)
    name = name or arch
    train_loader = make_train_loader(train_df, replace(cfg, seed=seed))
    val_loader = make_eval_loader(val_df, cfg.img_size)
    weights = class_weights(train_df)
    model = build_tl_model(arch)

    set_backbone_trainable(model, arch, False)
    model, head_hist = fit(model, train_loader, val_loader, replace(cfg, epochs=FREEZE_EPOCHS, lr=LR_HEAD),
                           weights, name=f"{name} (dernière couche)", verbose=verbose)
    head_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    set_backbone_trainable(model, arch, True)
    model, full_hist = fit(model, train_loader, val_loader, cfg, weights, name=f"{name} (réseau complet)",
                           verbose=verbose)

    hist = {k: head_hist[k] + full_hist[k] for k in ("loss_train", "loss_val", "f1_train", "f1_val")}
    if max(full_hist["f1_val"]) >= max(head_hist["f1_val"]):
        hist["best_epoch"] = len(head_hist["f1_val"]) + full_hist["best_epoch"]
    else:
        model.load_state_dict(head_state)
        hist["best_epoch"] = head_hist["best_epoch"]
    return model, hist


def save_history_plot(hist, arch, cfg):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for a, key, title in zip(ax, ("loss", "f1"), ("perte", "F1 macro")):
        epochs = range(1, len(hist[f"{key}_train"]) + 1)
        a.plot(epochs, hist[f"{key}_train"], label="train")
        a.plot(epochs, hist[f"{key}_val"], label="val")
        a.axvline(FREEZE_EPOCHS + 0.5, color="grey", ls="--", lw=1, label="dégel")
        a.set_title(f"{arch} : {title}")
        a.set_xlabel("époque")
        a.legend()
    plt.tight_layout()
    fig.savefig(cfg.figures_dir / f"courbes_{arch}.png", dpi=110)
    plt.close(fig)


def save_network(model, hist, arch, cfg):
    model = model.to("cpu").eval()
    for p in model.parameters():
        p.requires_grad = True
    torch.save(model.state_dict(), cfg.models_dir / f"{arch}.pt")
    example = torch.randn(1, 3, cfg.img_size, cfg.img_size)
    torch.jit.trace(model, example).save(str(cfg.models_dir / f"{arch}.ts.pt"))
    onnx_file = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, example, str(cfg.models_dir / f"{arch}.onnx"), input_names=["image"],
                              output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
        onnx_file = f"{arch}.onnx"
    except Exception as e:
        print("Export ONNX ignoré :", e)
    registry_file = cfg.models_dir / "modeles.json"
    registry = json.loads(registry_file.read_text(encoding="utf-8")) if registry_file.exists() else {}
    registry[arch] = {"type": "torch", "fichier": f"{arch}.ts.pt", "onnx": onnx_file, "img_size": cfg.img_size,
                      "f1_val": max(hist["f1_val"]), "meilleure_epoque": hist["best_epoch"]}
    registry_file.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def train_and_save(arch, cfg):
    cfg = tl_config(cfg)
    cfg.ensure_dirs()
    print("Calcul sur :", get_device())
    _, train_df, val_df, _ = load_split(cfg)
    print({"train": len(train_df), "val": len(val_df)})
    print("Poids de la perte :", dict(zip(CLASSES, class_weights(train_df).numpy().round(2))))

    print(f"\n--- Fine-tuning : {arch} ---")
    t0 = time.time()
    model, hist = train_tl(arch, train_df, val_df, cfg)
    print(f"Durée : {time.time() - t0:.0f} s")
    print(f"[{arch}] F1 macro val retenu = {max(hist['f1_val']):.3f} (époque {hist['best_epoch']})")
    save_history_plot(hist, arch, cfg)
    save_network(model, hist, arch, cfg)
    return model


def evaluate_tl(arch, cfg, split="val"):
    cfg = tl_config(cfg)
    cfg.ensure_dirs()
    weights_file = cfg.models_dir / f"{arch}.pt"
    if not weights_file.exists():
        raise FileNotFoundError(f"{weights_file} introuvable : lancez d'abord l'entraînement")
    _, _, val_df, test_df = load_split(cfg)
    frame = {"val": val_df, "test": test_df}[split]

    model = build_tl_model(arch, pretrained=False)
    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    y_true, probs = predict_proba(model, make_eval_loader(frame, cfg.img_size), get_device())
    y_pred = probs.argmax(1)

    scores = summary(y_true, y_pred)
    labels = list(range(len(CLASSES)))
    print(f"\n--- Évaluation de {arch} sur {split} ({len(frame)} images) ---")
    print({k: round(v, 3) for k, v in scores.items()})
    print(classification_report(y_true, y_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0))

    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, display_labels=CLASSES,
                                                   cmap="Blues", colorbar=False)
    disp.ax_.set_title(f"{arch} : {split}")
    disp.figure_.tight_layout()
    disp.figure_.savefig(cfg.figures_dir / f"confusion_{arch}_{split}.png", dpi=110)
    plt.close(disp.figure_)
    (cfg.out_dir / f"evaluation_{arch}_{split}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def cross_validate(arch, cfg):
    cfg = tl_config(cfg)
    cfg.ensure_dirs()
    uniq = load_split(cfg)[0]
    groups = uniq.drop_duplicates("groupe")[["groupe", "classe"]].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    rows = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(groups, groups.classe)):
        rest = groups.iloc[tr_idx]
        tr_g, va_g = train_test_split(rest, test_size=0.15, stratify=rest.classe, random_state=cfg.seed + fold)
        f_tr, f_va, f_te = (uniq[uniq.groupe.isin(set(g.groupe))] for g in (tr_g, va_g, groups.iloc[te_idx]))
        model, _ = train_tl(arch, f_tr, f_va, cfg, name=f"{arch} pli {fold + 1}", verbose=False,
                            seed=cfg.seed + fold)
        yt, pt = predict_proba(model, make_eval_loader(f_te, cfg.img_size), get_device())
        rows.append({"pli": fold + 1, **summary(yt, pt.argmax(1))})
    cv = pd.DataFrame(rows)
    cv.to_csv(cfg.out_dir / f"validation_croisee_{arch}.csv", index=False)
    print(f"\nValidation croisée de {arch} (moyenne et écart-type) :")
    print(cv.drop(columns="pli").agg(["mean", "std"]).T.round(3))
    return cv


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tuning et évaluation des modèles pré-entraînés")
    p.add_argument("action", nargs="?", choices=["train", "eval", "cv"], default="train",
                   help="train : entraîne puis évalue sur val ; eval : évalue ; cv : validation croisée")
    p.add_argument("--arch", choices=[*TL_CTORS, "all"], default=DEFAULT_ARCH)
    p.add_argument("--split", choices=["val", "test"], default="val", help="utilisé par l'action eval")
    args = p.parse_args()
    cfg = Config()
    for arch in (TL_CTORS if args.arch == "all" else [args.arch]):
        if args.action == "train":
            train_and_save(arch, cfg)
            evaluate_tl(arch, cfg, "val")
        elif args.action == "eval":
            evaluate_tl(arch, cfg, args.split)
        else:
            cross_validate(arch, cfg)
