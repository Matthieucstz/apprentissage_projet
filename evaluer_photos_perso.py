"""Test du SmallCNN et du ResNet-18 sur nos photos personnelles.

    python evaluer_photos_perso.py

Les modèles ont appris sur des imagettes de 50x50 pixels centrées sur un seul objet.
Chaque objet est donc détecté sur la photo (seuillage de couleur sur le fond sombre),
recadré dans un carré, puis réduit à 50x50 pixels comme les images du Potatoes Dataset.

- Photos d'un seul objet : étiquettes dans patates_personnelles/etiquettes.csv (4 classes).
  On teste aussi la photo entière réduite à 50x50, sans recadrage.
- Scènes à plusieurs objets : chaque objet est détecté puis étiqueté « pomme de terre » ou
  « plante » d'après sa couleur ; on évalue alors le tri en 3 groupes
  (pomme de terre = Good ou Damaged, Plant, Stone).

Produit : outputs/photos_perso/*.csv et outputs/figures/perso_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from donnees import CLASSES, Config, eval_transform, get_device
from entrainement_smallCNN import SmallCNN
from fineTunning import IMG_SIZE_TL, build_tl_model

PHOTO_DIR = Path("data/dataset_potatoes/patates_personnelles")
SRC_SIZE = 50          # taille des images du Potatoes Dataset
WORK = 800             # taille de travail pour la détection
MARGIN = 1.25          # demi-côté du carré = MARGIN x rayon de l'objet
GROUP = {"Good": "pomme de terre", "Damaged": "pomme de terre", "Plant": "plante", "Stone": "pierre"}
COLORS = {"Good": "#2ca02c", "Damaged": "#d62728", "Plant": "#1f77b4", "Stone": "#7f7f7f"}


# ------------------------------------------------------------------ Détection des objets
def load_photo(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def masks_of(small):
    hsv = np.array(small.convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    fg = (s > 0.22) & (v > 0.3)       # le plan de travail est sombre et peu saturé
    out = {}
    for name, m in (("pomme de terre", fg & (h < 55)), ("plante", fg & (h >= 55) & (h < 170))):
        m = ndi.binary_opening(m, iterations=2)
        out[name] = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    return out


def detect_single(small):
    """Photo d'un seul objet : plus grande composante, tous types confondus."""
    m = masks_of(small)
    m = m["pomme de terre"] | m["plante"]
    lab, n = ndi.label(m)
    k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    ys, xs = np.nonzero(lab == k)
    return [((ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2, max(np.ptp(ys), np.ptp(xs)) / 2, None)]


def detect_scene(small):
    """Scène : un carré par objet. Les pommes de terre collées sont séparées par les maxima
    de la transformée de distance ; le type (pomme de terre / plante) vient de la couleur."""
    H = small.size[1]
    found = []
    for name, m in masks_of(small).items():
        lab, n = ndi.label(m)
        for j in range(1, n + 1):
            comp = lab == j
            ys, xs = np.nonzero(comp)
            if comp.sum() < m.size * 0.002 or ys.mean() > 0.94 * H:   # bruit, sol en bas de la photo
                continue
            if name == "plante":
                found.append(((ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2,
                              max(np.ptp(ys), np.ptp(xs)) / 2, name))
                continue
            dt = ndi.distance_transform_edt(comp)
            rmax = dt.max()
            peak = (dt == ndi.maximum_filter(dt, size=int(rmax * 1.2))) & (dt > 0.55 * rmax)
            kept = []
            for y, x in sorted(np.argwhere(peak), key=lambda c: -dt[c[0], c[1]]):
                if all((y - py) ** 2 + (x - px) ** 2 > (0.9 * max(pr, dt[y, x])) ** 2 for py, px, pr in kept):
                    kept.append((y, x, dt[y, x]))
            found += [(y, x, r, name) for y, x, r in kept]
    radii = [r for *_, r, name in found if name == "pomme de terre"]
    if radii:   # on écarte les fragments beaucoup plus petits qu'une pomme de terre
        med = np.median(radii)
        found = [f for f in found if f[3] != "pomme de terre" or f[2] >= 0.45 * med]
    return found


def crop(photo, scale, y, x, r):
    """Carré centré sur l'objet, dans l'image pleine résolution, réduit à 50x50."""
    W, H = photo.size
    r = min(r * MARGIN * scale, W / 2, H / 2)
    y = min(max(y * scale, r), H - r)     # le carré est replacé dans la photo
    x = min(max(x * scale, r), W - r)
    box = tuple(int(round(v)) for v in (x - r, y - r, x + r, y + r))
    return np.array(photo.crop(box).resize((SRC_SIZE, SRC_SIZE), Image.BICUBIC)), box


def whole(photo):
    """Photo entière (carré central) réduite à 50x50, sans détection."""
    return np.array(ImageOps.fit(photo, (SRC_SIZE, SRC_SIZE), Image.BICUBIC))


def dataset_color_stats(cfg):
    """Moyenne et écart-type de chaque canal RGB sur les images d'entraînement."""
    from donnees import get_image, load_split
    px = np.concatenate([get_image(p).reshape(-1, 3) for p in load_split(cfg)[1].path]).astype(float)
    return px.mean(0), px.std(0)


def match_colors(im, stats):
    """Ramène la moyenne et l'écart-type de chaque canal à ceux du Potatoes Dataset."""
    mean, std = stats
    x = im.reshape(-1, 3).astype(float)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6) * std + mean
    return np.clip(x, 0, 255).astype(np.uint8).reshape(im.shape)


# ------------------------------------------------------------------ Modèles
def load_models(cfg):
    small = SmallCNN()
    small.load_state_dict(torch.load(cfg.models_dir / "SmallCNN.pt", map_location="cpu", weights_only=True))
    res = build_tl_model("resnet18", pretrained=False)
    res.load_state_dict(torch.load(cfg.models_dir / "resnet18.pt", map_location="cpu", weights_only=True))
    return {"SmallCNN": (small, cfg.img_size), "ResNet-18": (res, IMG_SIZE_TL)}


def predict(models, images):
    dev = get_device()
    out = {}
    with torch.no_grad():
        for name, (m, size) in models.items():
            m.to(dev).eval()
            t = eval_transform(size)
            x = torch.stack([t(im) for im in images]).to(dev)
            p = torch.softmax(m(x), 1).cpu().numpy()
            out[name] = p
    return out


# ------------------------------------------------------------------ Figures
def mosaic(path, images, rows, models):
    n = len(images)
    cols = min(n, 7)
    nr = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(cols * 1.55, nr * 2.05))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for i, (im, r) in enumerate(zip(images, rows)):
        axes[i].imshow(im)
        lines = [f"vrai : {r['vrai']}"] + [f"{m[:5]} : {r[m]}" for m in models]
        axes[i].set_title("\n".join(lines), fontsize=7, loc="left")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def scene_figure(path, photo, boxes, preds, title):
    fig, ax = plt.subplots(figsize=(6, 6 * photo.size[1] / photo.size[0]))
    ax.imshow(photo)
    for (x0, y0, x1, y1), c in zip(boxes, preds):
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2, ec=COLORS[c]))
    ax.legend(handles=[mpatches.Patch(color=COLORS[c], label=c) for c in CLASSES], loc="lower right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ Programme principal
def main():
    cfg = Config()
    out = cfg.out_dir / "photos_perso"
    out.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(PHOTO_DIR / "etiquettes.csv")
    models = load_models(cfg)
    names = list(models)
    stats = dataset_color_stats(cfg)
    print("Couleur moyenne du dataset (RGB) :", stats[0].round(1), "écart-type :", stats[1].round(1))
    results = {}

    # ---- Photos d'un seul objet
    single = labels[labels.classe != "scene"].reset_index(drop=True)
    crops, wholes = [], []
    for f in single.fichier:
        photo = load_photo(PHOTO_DIR / f)
        small = photo.copy(); small.thumbnail((WORK, WORK))
        scale = photo.size[0] / small.size[0]
        (y, x, r, _), = detect_single(small)
        crops.append(crop(photo, scale, y, x, r)[0])
        wholes.append(whole(photo))
    y_true = single.classe.map(CLASSES.index).values
    rows = single[["fichier"]].assign(vrai=single.classe)
    adjusted = [match_colors(im, stats) for im in crops]
    for variant, imgs in (("recadree", crops), ("entiere", wholes), ("couleurs", adjusted)):
        probs = predict(models, imgs)
        for m in names:
            pred = probs[m].argmax(1)
            rows[f"{m} ({variant})"] = [CLASSES[k] for k in pred]
            results[f"{m} / objet seul / {variant}"] = {
                "correctes": int((pred == y_true).sum()), "total": len(y_true),
                "accuracy": float(accuracy_score(y_true, pred)),
                "f1_macro_3_classes": float(f1_score(y_true, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                "confusion": confusion_matrix(y_true, pred, labels=range(4)).tolist()}
    rows.to_csv(out / "predictions_objets_seuls.csv", index=False)
    print(rows.to_string(index=False))
    mosaic(cfg.figures_dir / "perso_objets_seuls.png", crops,
           [{"vrai": r.vrai, **{m: r[f"{m} (recadree)"] for m in names}} for _, r in rows.iterrows()], names)
    mosaic(cfg.figures_dir / "perso_objets_seuls_couleurs.png", adjusted,
           [{"vrai": r.vrai, **{m: r[f"{m} (couleurs)"] for m in names}} for _, r in rows.iterrows()], names)

    # ---- Scènes à plusieurs objets
    scene_rows, scene_crops = [], []
    for f in labels[labels.classe == "scene"].fichier:
        photo = load_photo(PHOTO_DIR / f)
        small = photo.copy(); small.thumbnail((WORK, WORK))
        scale = photo.size[0] / small.size[0]
        objs = detect_scene(small)
        imgs, boxes = zip(*[crop(photo, scale, y, x, r) for y, x, r, _ in objs])
        probs = predict(models, list(imgs))
        probs_c = predict(models, [match_colors(im, stats) for im in imgs])
        for i, (o, b) in enumerate(zip(objs, boxes)):
            scene_rows.append({"fichier": f, "objet": i, "groupe_vrai": o[3], "boite": b,
                               **{m: CLASSES[probs[m][i].argmax()] for m in names},
                               **{f"{m} (couleurs)": CLASSES[probs_c[m][i].argmax()] for m in names}})
        scene_crops += list(imgs)
        if f in ("IMG_0267.jpeg", "IMG_0270.jpeg"):
            for suffix, pr, txt in (("brut", probs, "couleurs d'origine"), ("couleurs", probs_c, "couleurs ajustées")):
                scene_figure(cfg.figures_dir / f"perso_scene_{f[4:8]}_{suffix}.png", photo, boxes,
                             [CLASSES[k] for k in pr["ResNet-18"].argmax(1)], f"ResNet-18, {txt}")
    sc = pd.DataFrame(scene_rows)
    sc.to_csv(out / "predictions_scenes.csv", index=False)
    print(f"\n{len(sc)} objets détectés dans les scènes :", sc.groupe_vrai.value_counts().to_dict())
    for m in names + [f"{m} (couleurs)" for m in names]:
        g = sc[m].map(GROUP)
        print(f"\n{m} : prédictions par groupe réel\n", pd.crosstab(sc.groupe_vrai, sc[m]))
        results[f"{m} / scenes"] = {
            "objets": len(sc), "groupe_correct": int((g == sc.groupe_vrai).sum()),
            "accuracy_groupe": float((g == sc.groupe_vrai).mean()),
            "repartition": {gv: sc[sc.groupe_vrai == gv][m].value_counts().to_dict() for gv in sc.groupe_vrai.unique()}}
    mosaic(cfg.figures_dir / "perso_objets_scenes.png", scene_crops[:28],
           [{"vrai": r.groupe_vrai, **{m: r[m] for m in names}} for _, r in sc.head(28).iterrows()], names)

    (out / "resultats.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n", json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("confusion", "repartition")}
                            for k, v in results.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
