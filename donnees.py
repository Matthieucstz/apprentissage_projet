import hashlib
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

CLASSES = ["Good", "Damaged", "Plant", "Stone"]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DOMAIN_OF_SPLIT = {"test1": "lavée", "test2": "non lavée"}

@dataclass
class Config:
    data_zip: Path = Path("dataset_potatoes.zip")
    data_dir: Path = Path("data")
    out_dir: Path = Path("outputs")
    seed: int = 67
    split: tuple = (0.70, 0.15, 0.15)
    phash_threshold: int = 2

    img_size: int = 64

    batch_size: int = 64
    patience: int = 10      
    epochs: int = 40
    lr: float = 1e-3
    cv_folds: int = 5


    def __post_init__(self):
        self.data_zip, self.data_dir, self.out_dir = Path(self.data_zip), Path(self.data_dir), Path(self.out_dir)

    @property
    def models_dir(self): return self.out_dir / "modeles"
    @property
    def export_dir(self): return self.out_dir / "export"
    @property
    def figures_dir(self): return self.out_dir / "figures"
    @property
    def split_csv(self): return self.out_dir / "decoupage.csv"


    def ensure_dirs(self):
        for d in (self.out_dir, self.models_dir, self.export_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_IMAGES = {}

def get_image(path):
    path = str(path)
    if path not in _IMAGES:
        _IMAGES[path] = np.array(Image.open(path).convert("RGB"))
    return _IMAGES[path]


def eval_transform(size):
    return T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                      T.Resize((size, size), antialias=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class PotatoDataset(Dataset):
    def __init__(self, frame, transform):
        self.paths, self.y, self.t = list(frame.path), list(frame.y), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.t(get_image(self.paths[i])), self.y[i]


def save_mosaic(path, paths_by_row, titles, n=10, title=None):
    fig, axes = plt.subplots(len(paths_by_row), n, figsize=(n * 1.2, len(paths_by_row) * 1.35))
    axes = np.atleast_2d(axes)
    for r, (paths, t) in enumerate(zip(paths_by_row, titles)):
        for c in range(n):
            axes[r, c].axis("off")
            if c < len(paths):
                axes[r, c].imshow(get_image(paths[c]))
        axes[r, 0].set_title(t, loc="left", fontsize=9)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def extract_dataset(cfg):
    if not any(cfg.data_dir.rglob("*.bmp")):
        if not cfg.data_zip.exists():
            raise FileNotFoundError(f"Archive introuvable : {cfg.data_zip.resolve()}")
        with zipfile.ZipFile(cfg.data_zip) as z:
            z.extractall(cfg.data_dir)
    return next(cfg.data_dir.rglob("*.bmp")).parents[2]


def build_index(root):
    rows = [{"path": str(p), "split_officiel": p.parts[-3], "classe": p.parts[-2],
             "md5": hashlib.md5(p.read_bytes()).hexdigest()}
            for p in sorted(Path(root).glob("*/*/*.bmp"))]
    df = pd.DataFrame(rows)
    if set(df.classe) != set(CLASSES):
        raise ValueError(f"Classes inattendues : {set(df.classe)}")
    df["y"] = df.classe.map({c: i for i, c in enumerate(CLASSES)})
    return df


def explore(df, cfg):
    print(pd.crosstab(df.split_officiel, df.classe, margins=True)[CLASSES + ["All"]], "\n")
    print("Tailles d'image :", dict(pd.Series([get_image(p).shape for p in df.path]).value_counts()))

    rng = np.random.default_rng(cfg.seed)
    save_mosaic(cfg.figures_dir / "exemples.png",
                [list(rng.choice(df[df.classe == c].path, 10, replace=False)) for c in CLASSES],
                [f"c" for c in CLASSES])

    def color_stats(p):
        rgb = get_image(p).astype(np.float32) / 255
        hsv = np.array(Image.fromarray(get_image(p)).convert("HSV"), dtype=np.float32) / 255
        return [*rgb.reshape(-1, 3).mean(0), *hsv.reshape(-1, 3).mean(0)]

    stats = pd.DataFrame([color_stats(p) for p in df.path], columns=["R", "G", "B", "H", "S", "V"])
    stats["classe"] = df.classe.values
    print("\nCouleur moyenne par classe :\n", stats.groupby("classe").mean().loc[CLASSES].round(3))


def dedup_exact(df):
    groups = df.groupby("md5")
    if not (groups.classe.nunique() == 1).all():
        raise ValueError("Des fichiers identiques portent des étiquettes différentes")
    uniq = groups.agg(path=("path", "first"), classe=("classe", "first"), y=("y", "first"),
                      splits=("split_officiel", lambda s: "|".join(sorted(set(s)))),
                      n_copies=("path", "size")).reset_index()
    uniq["domaine"] = uniq.splits.apply(
        lambda ss: "/".join(sorted({DOMAIN_OF_SPLIT[s] for s in ss.split("|") if s in DOMAIN_OF_SPLIT})) or "inconnu")
    return uniq


def leakage(df):
    train_md5 = set(df[df.split_officiel == "train"].md5)
    return df[df.split_officiel != "train"].groupby("split_officiel").md5.apply(lambda s: s.isin(train_md5).mean())


def _orientations(img):
    out = []
    for k in range(4):
        r = img.rotate(90 * k, expand=True)
        out += [r, r.transpose(Image.FLIP_LEFT_RIGHT)]
    return out


def _hash_bits(img):
    return imagehash.phash(img).hash.flatten()


def near_duplicates(uniq, threshold):
    uniq = uniq.copy()
    h0 = np.stack([_hash_bits(Image.fromarray(get_image(p))) for p in uniq.path])
    h8 = np.stack([[_hash_bits(o) for o in _orientations(Image.fromarray(get_image(p)))] for p in uniq.path])
    dist = np.full((len(uniq), len(uniq)), 64, dtype=np.int16)
    for k in range(8):
        dist = np.minimum(dist, (h0[:, None, :] != h8[None, :, k, :]).sum(-1))
    np.fill_diagonal(dist, 64)

    parent = list(range(len(uniq)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    labels = uniq.classe.values
    pairs = np.argwhere(np.triu(dist <= threshold, 1)) if threshold > 0 else np.empty((0, 2), int)
    same = [(i, j) for i, j in pairs if labels[i] == labels[j]]
    conflicts = [(i, j) for i, j in pairs if labels[i] != labels[j]]
    for i, j in same:
        parent[find(i)] = find(j)
    uniq["groupe"] = [find(i) for i in range(len(uniq))]
    return uniq, same, conflicts


def make_split(uniq, cfg):
    g = uniq.drop_duplicates("groupe")[["groupe", "classe"]]
    s = cfg.split
    g_train, g_tmp = train_test_split(g, test_size=1 - s[0], stratify=g.classe, random_state=cfg.seed)
    g_val, g_test = train_test_split(g_tmp, test_size=s[2] / (s[1] + s[2]), stratify=g_tmp.classe, random_state=cfg.seed)
    mapping = {**{x: "train" for x in g_train.groupe}, **{x: "val" for x in g_val.groupe},
               **{x: "test" for x in g_test.groupe}}
    uniq = uniq.copy()
    uniq["split"] = uniq.groupe.map(mapping)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(uniq[uniq.split == a].groupe) & set(uniq[uniq.split == b].groupe)
    return uniq


def load_split(cfg):
    if not cfg.split_csv.exists():
        raise FileNotFoundError(f"{cfg.split_csv} introuvable : lancez d'abord l'étape « donnees »")
    uniq = pd.read_csv(cfg.split_csv)
    return (uniq, *(uniq[uniq.split == s].reset_index(drop=True) for s in ("train", "val", "test")))


def run(cfg):
    cfg.ensure_dirs()
    root = extract_dataset(cfg)
    print("Racine du dataset :", root)
    df = build_index(root)
    df.to_csv(cfg.out_dir / "index_fichiers.csv", index=False)
    explore(df, cfg)

    uniq = dedup_exact(df)
    print(f"\n{len(df)} fichiers -> {len(uniq)} images uniques (doublons exacts)")
    print("Part des images déjà présentes dans train :",
          {k: f"{v:.1%}" for k, v in leakage(df).items()})

    uniq, same, conflicts = near_duplicates(uniq, cfg.phash_threshold)
    print(f"Quasi-doublons (pHash <= {cfg.phash_threshold}) : {len(same)} paires fusionnées, "
          f"{len(conflicts)} entre classes différentes (non fusionnées)")
    if same:
        save_mosaic(cfg.figures_dir / "quasi_doublons.png", [[uniq.path[i] for i, _ in same[:10]],
                    [uniq.path[j] for _, j in same[:10]]], ["image A", "quasi-doublon B"],
                    n=min(10, len(same)), title="Paires fusionnées par pHash (à vérifier à l'oeil)")

    counts = pd.DataFrame({"fichiers": df.classe.value_counts(),
                           "uniques (MD5)": uniq.classe.value_counts(),
                           "objets (MD5 + pHash)": uniq.drop_duplicates("groupe").classe.value_counts()}).loc[CLASSES]
    print("\n", counts)

    uniq = make_split(uniq, cfg)
    uniq.to_csv(cfg.split_csv, index=False)
    print("\nDécoupage enregistré :", cfg.split_csv)
    print(pd.crosstab(uniq.split, uniq.classe, margins=True).loc[["train", "val", "test", "All"], CLASSES + ["All"]])
    return uniq


if __name__ == "__main__":
    run(Config())
