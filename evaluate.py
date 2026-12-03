import argparse
import json

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from torch.utils.data import DataLoader

from donnees import CLASSES, Config, PotatoDataset, eval_transform, get_device, load_split


def make_eval_loader(frame, size):
    return DataLoader(PotatoDataset(frame, eval_transform(size)), batch_size=256)


def predict_proba(model, loader, device):
    model.to(device).eval()
    ys, probs = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(F.softmax(model(x.to(device)), 1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


def summary(y_true, y_pred):
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro"))}


def evaluate(model, cfg, split="val"):
    """Charge les poids et évalue sur « val » ou « test »."""
    cfg.ensure_dirs()
    weights_file = cfg.models_dir / "SmallCNN.pt"
    if not weights_file.exists():
        raise FileNotFoundError(f"{weights_file} introuvable : lancez d'abord l'entraînement")
    _, _, val_df, test_df = load_split(cfg)
    frame = {"val": val_df, "test": test_df}[split]

    model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    y_true, probs = predict_proba(model, make_eval_loader(frame, cfg.img_size), get_device())
    y_pred = probs.argmax(1)

    scores = summary(y_true, y_pred)
    labels = list(range(len(CLASSES)))
    print(f"\n--- Évaluation sur {split} ({len(frame)} images) ---")
    print({k: round(v, 3) for k, v in scores.items()})
    print(classification_report(y_true, y_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0))

    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, display_labels=CLASSES,
                                                   cmap="Blues", colorbar=False)
    disp.ax_.set_title(f"SmallCNN : {split}")
    disp.figure_.tight_layout()
    disp.figure_.savefig(cfg.figures_dir / f"confusion_{split}.png", dpi=110)
    plt.close(disp.figure_)
    (cfg.out_dir / f"evaluation_{split}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main():
    """Evaluation du modèle sans réentrainer """

    from entrainement_smallCNN import SmallCNN

    p = argparse.ArgumentParser(description="Évaluation du SmallCNN")
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    evaluate(SmallCNN(), Config(), args.split)


if __name__ == "__main__":
    main()
