"""Étape « yolo » : YOLO (Ultralytics) en mode classification.

Entraîne un classifieur YOLO (par défaut yolo11n-cls, pré-entraîné sur ImageNet) sur le même
découpage sans doublons que les autres modèles (outputs/decoupage.csv), puis l'ajoute au registre
outputs/modeles/modeles.json. L'étape « evaluation » le compare ensuite aux autres modèles sur
exactement le même jeu de test.

Produit : outputs/yolo_dataset/ (images rangées au format attendu par Ultralytics),
          outputs/yolo_runs/ (journaux d'entraînement), outputs/modeles/YOLO.pt (+ .onnx).
Nécessite : pip install ultralytics
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from donnees import CLASSES, load_split, seed_everything


def _yolo():
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("Le module « ultralytics » est requis pour l'étape yolo : pip install ultralytics") from e
    return YOLO


# ------------------------------------------------------------------ Préparation du dataset
def prepare_dataset(cfg, uniq):
    """Range les images uniques en train/val/test/<classe>/ comme l'attend Ultralytics.

    Le découpage est celui de l'étape « donnees » : aucun objet n'est partagé entre deux dossiers.
    Avec cfg.yolo_oversample, les images des classes rares sont recopiées dans train/ jusqu'à
    atteindre à peu près l'effectif de la classe majoritaire (YOLO n'a pas de poids de classe).
    """
    root = cfg.out_dir / "yolo_dataset"
    if root.exists():
        shutil.rmtree(root)
    for split in ("train", "val", "test"):
        part = uniq[uniq.split == split]
        counts = part.classe.value_counts()
        for cls in CLASSES:
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            rows = part[part.classe == cls]
            copies = 1
            if split == "train" and cfg.yolo_oversample and len(rows):
                copies = max(1, round(counts.max() / len(rows)))
            for _, r in rows.iterrows():
                src = Path(r.path)
                for k in range(copies):
                    shutil.copy(src, d / f"{r.md5}_{k}{src.suffix}")
    summary = {s: {c: len(list((root / s / c).iterdir())) for c in CLASSES} for s in ("train", "val", "test")}
    print("Images par dossier (train après suréchantillonnage) :", summary)
    return root


# ------------------------------------------------------------------ Prédiction
def predict_proba_yolo(weights, paths, imgsz, batch=64):
    """Probabilités (N, 4) dans l'ordre de donnees.CLASSES, quel que soit l'ordre interne de YOLO."""
    model = _yolo()(str(weights))
    order = [{v: k for k, v in model.names.items()}[c] for c in CLASSES]
    paths = [str(p) for p in paths]
    probs = []
    for i in range(0, len(paths), batch):
        for r in model.predict(paths[i:i + batch], imgsz=imgsz, verbose=False):
            probs.append(r.probs.data.cpu().numpy()[order])
    return np.array(probs)


# ------------------------------------------------------------------ Point d'entrée de l'étape
def run(cfg):
    cfg.ensure_dirs()
    YOLO = _yolo()
    seed_everything(cfg.seed)
    uniq, _, val_df, _ = load_split(cfg)
    data = prepare_dataset(cfg, uniq)

    t0 = time.time()
    model = YOLO(cfg.yolo_model)          # téléchargé automatiquement au premier lancement
    model.train(
        data=str(data.resolve()), imgsz=cfg.yolo_imgsz, epochs=cfg.epochs_yolo, batch=cfg.batch_size,
        patience=cfg.patience, seed=cfg.seed, deterministic=True,
        project=str((cfg.out_dir / "yolo_runs").resolve()), name="classification", exist_ok=True,
        # Augmentations : caméra perpendiculaire au tapis -> retournements dans les deux sens ;
        # variations de couleur modérées, car la couleur distingue terre, feuilles et pourriture.
        fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.2, auto_augment=None,
        plots=True, verbose=False,
    )
    print(f"Durée : {time.time() - t0:.0f} s")

    best = Path(model.trainer.best)
    dest = cfg.models_dir / "YOLO.pt"
    shutil.copy(best, dest)

    # F1 macro de validation, calculé comme pour les autres modèles (sur les images uniques de val)
    pv = predict_proba_yolo(dest, val_df.path, cfg.yolo_imgsz)
    f1_val = float(f1_score(val_df.y, pv.argmax(1), average="macro"))
    print(f"[YOLO] F1 macro val = {f1_val:.3f}")

    onnx_file = None
    try:
        out = YOLO(str(dest)).export(format="onnx", imgsz=cfg.yolo_imgsz, verbose=False)
        onnx_file = Path(out).name
        print("Export ONNX : OK")
    except Exception as e:
        print("Export ONNX ignoré :", e)

    # Ajout au registre partagé avec les autres modèles (lu par l'étape « evaluation »)
    path = cfg.models_dir / "modeles.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    registry["YOLO"] = {"type": "yolo", "fichier": dest.name, "onnx": onnx_file, "img_size": cfg.yolo_imgsz,
                        "f1_val": f1_val, "base": cfg.yolo_model}
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2))
    return registry["YOLO"]
