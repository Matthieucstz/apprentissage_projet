"""Génère rapport/diaporama.pptx à partir des figures du rapport.

    pip install python-pptx
    python rapport/generer_diaporama.py
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
IMG = HERE / "images"
OUT = HERE / "diaporama.pptx"

# ------------------------------------------------------------------ Style
HEAD, BODY = "Cambria", "Calibri"
SOIL = "2E2520"       # couleur dominante (terre)
TEXT = "2E2520"
MUTED = "6B635C"
CARD = "F1F3EF"
WHITE = "FFFFFF"
CREAM_TXT = "EADFC8"  # texte secondaire sur fond sombre
CLS = {"Good": "C8962E", "Damaged": "A63D2A", "Plant": "4E7D32", "Stone": "7A7A7A"}
GOLD, RED, GREEN, GREY = CLS["Good"], CLS["Damaged"], CLS["Plant"], CLS["Stone"]

W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(SOIL if dark else WHITE)
    return s


def _bullet(p, on):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    if on:
        pPr.set("marL", str(Emu(Inches(0.28))))
        pPr.set("indent", str(-Emu(Inches(0.28))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
    else:
        pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def text(slide, x, y, w, h, paras, size=16, color=TEXT, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space=6, name=None):
    """paras : liste de chaînes, ou de listes de segments (texte, {bold, color, size, italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        _bullet(p, bullets)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def title(slide, t, dark=False):
    text(slide, 0.6, 0.38, 12.1, 0.9, t, size=32, font=HEAD, bold=True, color=WHITE if dark else SOIL,
         anchor=MSO_ANCHOR.MIDDLE, name="Titre")


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def circle(slide, x, y, d, fill, label="", size=16):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    if label:
        tf = c.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
        r.font.color.rgb = rgb(WHITE)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def image(slide, name, x, y, w, h, align="center"):
    """Place l'image dans le cadre (x, y, w, h) sans la déformer."""
    iw, ih = Image.open(IMG / name).size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    dx = {"center": (w - dw) / 2, "left": 0, "right": w - dw}[align]
    return slide.shapes.add_picture(str(IMG / name), Inches(x + dx), Inches(y + (h - dh) / 2), Inches(dw), Inches(dh))


def stat(slide, x, y, w, big, label, color=SOIL, bg=CARD, h=1.55, big_size=38):
    box(slide, x, y, w, h, fill=bg)
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.75, big, size=big_size, font=HEAD, bold=True, color=color,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.25, y + 0.92, w - 0.5, h - 1.0, label, size=14, color=MUTED)


def table(slide, x, y, w, rows, col_w, size=14, header_fill=SOIL, row_h=0.42, bold_last=False, highlight=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    for e in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(e)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(header_fill if i == 0 else (CARD if i % 2 == 0 else WHITE))
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = str(val)
            r.font.name, r.font.size = BODY, Pt(size)
            hl = highlight and (i, j) in highlight
            r.font.bold = i == 0 or (bold_last and i == len(rows) - 1) or hl
            r.font.color.rgb = rgb(WHITE if i == 0 else (RED if hl else TEXT))
    return shp


def caption(slide, x, y, w, t, dark=False):
    text(slide, x, y, w, 0.35, t, size=11, color=CREAM_TXT if dark else MUTED)


def arrow(slide, x, y, w=0.4, h=0.35, color=MUTED):
    a = box(slide, x, y, w, h, fill=color, shape=MSO_SHAPE.RIGHT_ARROW)
    return a


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ================================================================== 1. Titre
s = new_slide()
image(s, "exemples_potatoes.png", 7.0, 0.9, 5.8, 3.4, align="right")
text(s, 0.7, 1.3, 6.2, 2.2, "Tri automatique de pommes de terre", size=46, font=HEAD, bold=True, color=SOIL,
     anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.7, 3.65, 6.2, 1.0, "Classification d'images sur le Potatoes Dataset : CNN à partir de zéro et ResNet-18 préentraîné",
     size=18, color=MUTED)
text(s, 0.7, 5.6, 6.5, 1.0, [[("8INF883 — Projet", {"bold": True, "color": SOIL})],
                             "Kenan Le Mouel · Antoine Bertucat · Mathieu Castetz"], size=16, color=MUTED, space=4)
image(s, "Logo_DIM20.jpg", 10.0, 5.83, 2.55, 0.89)
notes(s, "Présentation de notre projet : trier automatiquement les objets d'une ligne de tri de pommes de terre "
         "à partir d'images, en comparant un CNN conçu par nous et un ResNet-18 préentraîné sur ImageNet.")

# ================================================================== 2. Objectif
s = new_slide()
title(s, "Objectif : trier 4 types d'objets sur un tapis de tri")
image(s, "exemples_potatoes.png", 0.6, 1.55, 6.6, 5.2, align="left")
items = [("Good", "Pomme de terre saine", "Vendable, sans défaut visible"),
         ("Damaged", "Pomme de terre abîmée", "Coupée, pourrie ou malade"),
         ("Plant", "Résidu végétal", "Fanes, feuilles, mauvaises herbes"),
         ("Stone", "Pierre ou motte", "Souvent proche d'une pomme de terre")]
for i, (c, t1, t2) in enumerate(items):
    y = 1.7 + i * 1.25
    circle(s, 7.7, y + 0.08, 0.7, CLS[c], str(i + 1), size=18)
    text(s, 8.65, y, 4.1, 1.1, [[(t1, {"bold": True, "size": 18})], [(f"{c} — {t2}", {"color": MUTED})]],
         size=15, space=2)
notes(s, "Le jeu de données contient quatre classes. Les images montrent un seul objet vu du dessus, sur le tapis. "
         "La difficulté principale sera de distinguer une pomme de terre saine d'une pomme de terre abîmée, "
         "et parfois une pomme de terre sombre d'une pierre.")

# ================================================================== 3. Le dataset
s = new_slide()
title(s, "Le Potatoes Dataset : 4 145 imagettes industrielles")
stat(s, 0.6, 1.6, 2.8, "4 145", "fichiers BMP", color=SOIL)
stat(s, 3.6, 1.6, 2.8, "50 × 50", "pixels par image", color=SOIL)
stat(s, 0.6, 3.4, 2.8, "4", "classes", color=SOIL)
stat(s, 3.6, 3.4, 2.8, "5", "ensembles officiels", color=SOIL)
text(s, 0.6, 5.25, 5.8, 1.6, ["Université de Pardubice, 2025 (CC BY 4.0)",
                              "Caméra Basler à la verticale d'un tapis de tri",
                              "Pommes de terre lavées et non lavées"],
     size=15, bullets=True, space=4, color=MUTED)
table(s, 6.9, 1.6, 5.85, [["Ensemble officiel", "Good", "Damaged", "Plant", "Stone"],
                          ["train", 802, 724, 604, 568],
                          ["val", 174, 154, 130, 122],
                          ["test1 (lavées)", 87, 77, 65, 61],
                          ["test2 (non lavées)", 87, 77, 65, 61],
                          ["test3 (mélange)", 86, 76, 65, 60],
                          ["Total", "1 236", "1 108", 929, 872]],
      [2.05, 0.95, 1.0, 0.9, 0.95], size=14, bold_last=True, row_h=0.5)
caption(s, 6.9, 5.25, 5.85, "À première vue, des classes plutôt équilibrées… avant la vérification des doublons.")
notes(s, "Les images sont très petites et souvent floues à cause du mouvement du tapis. "
         "Le découpage officiel prévoit trois ensembles de test : pommes de terre lavées, non lavées, et un mélange.")

# ================================================================== 4. Doublons exacts
s = new_slide()
title(s, "Plus des deux tiers des fichiers sont des copies")
box(s, 0.6, 1.6, 5.4, 4.0)
text(s, 0.9, 1.85, 4.8, 0.4, "Empreinte MD5 de chaque fichier", size=15, color=MUTED)
text(s, 0.9, 2.35, 4.8, 1.0, [[("4 145", {"color": MUTED}), ("  →  ", {"color": MUTED}), ("1 294", {"color": RED})]],
     size=48, font=HEAD, bold=True)
text(s, 0.9, 3.45, 4.8, 2.0, ["fichiers → images réellement différentes",
                              "jusqu'à 25 copies d'une même image",
                              "aucune copie avec deux étiquettes différentes"],
     size=15, bullets=True, space=5)
cd = CategoryChartData()
cd.categories = ["val", "test1 (lavées)", "test2 (non lavées)", "test3 (mélange)"]
cd.add_series("Images déjà présentes dans train (%)", (77.8, 85.5, 75.2, 79.4))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.5), Inches(1.6), Inches(6.25), Inches(4.0), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Part des images déjà présentes dans train (%)"
tp = ch.chart_title.text_frame.paragraphs[0].runs[0].font
tp.size, tp.bold, tp.name = Pt(14), True, BODY
tp.color.rgb = rgb(TEXT)
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked = '0.0" %"', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.name = Pt(13), BODY
dl.font.color.rgb = rgb(TEXT)
pl.series[0].format.fill.solid()
pl.series[0].format.fill.fore_color.rgb = rgb(RED)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 100, 0
va.has_major_gridlines = False
va.visible = False
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(13), BODY
ca.tick_labels.font.color.rgb = rgb(TEXT)
ca.format.line.fill.background()
ca.reverse_order = True
box(s, 0.6, 5.9, 12.15, 0.95, fill=SOIL)
text(s, 0.9, 5.9, 11.6, 0.95, [[("Conséquence : ", {"bold": True, "color": WHITE}),
                                ("le découpage officiel est inutilisable. Nous refaisons notre propre découpage "
                                 "à partir des images uniques.", {"color": CREAM_TXT})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "C'est le résultat le plus important de l'analyse. Entre 75 et 86 % des images de test officielles "
         "sont déjà, à l'identique, dans l'ensemble d'entraînement. Un modèle évalué sur ce découpage serait jugé "
         "sur des images qu'il a apprises par cœur.")

# ================================================================== 5. Quasi-doublons
s = new_slide()
title(s, "Un même objet apparaît aussi sous plusieurs angles")
image(s, "quasi_doublons.png", 0.6, 1.45, 12.15, 2.75)
steps = [("pHash", "Hachage perceptuel, comparé aux 8 orientations de chaque image (rotations et miroirs)"),
         ("≤ 2 bits", "Seuil bas : à 50 × 50 pixels, des objets différents se ressemblent vite"),
         ("1 458", "paires de quasi-doublons, toutes dans la même classe"),
         ("755", "objets distincts une fois les quasi-doublons regroupés")]
for i, (big, lab) in enumerate(steps):
    x = 0.6 + i * 3.1
    box(s, x, 4.55, 2.85, 2.3)
    text(s, x + 0.25, 4.7, 2.35, 0.75, big, size=30, font=HEAD, bold=True, color=SOIL if i < 3 else RED,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 5.5, 2.35, 1.3, lab, size=14, color=MUTED)
notes(s, "Le MD5 ne trouve que les fichiers strictement identiques. Avec le pHash, nous trouvons aussi les photos "
         "d'un même objet tourné ou légèrement déplacé. Nous ne les supprimons pas : nous les gardons ensemble "
         "lors du découpage, pour qu'un objet vu à l'entraînement ne réapparaisse pas dans le test.")

# ================================================================== 6. Après nettoyage
s = new_slide()
title(s, "Après nettoyage : des classes très déséquilibrées")
image(s, "repartition_potatoes.png", 0.6, 1.4, 12.15, 3.95)
cards = [("869 / 220 / 205", "images train / val / test, découpage 70 / 15 / 15 par objet"),
         ("60 %", "des images sont des pommes de terre saines (Good)"),
         ("7", "pierres seulement dans la validation, 13 dans le test")]
for i, (big, lab) in enumerate(cards):
    x = 0.6 + i * 4.1
    stat(s, x, 5.5, 3.85, big, lab, color=RED if i == 2 else SOIL, h=1.45, big_size=28)
notes(s, "Le découpage est stratifié par classe et se fait par objet : toutes les images d'un même groupe de "
         "quasi-doublons vont dans le même ensemble. Les classes Plant et Stone ne comptent plus qu'une "
         "quarantaine d'objets chacune. Nous utilisons donc le F1-score macro en plus de l'exactitude.")

# ================================================================== 7. Préparation
s = new_slide()
title(s, "Préparer les images et compenser le déséquilibre")
steps = [("1", "Redimensionner", "64 × 64 pour notre CNN, 128 × 128 pour le ResNet-18", SOIL),
         ("2", "Normaliser", "Moyenne et écart-type d'ImageNet, pour les deux modèles", SOIL),
         ("3", "Augmenter", "Miroirs, rotations de 90°, petite affine, couleurs légèrement modifiées", GREEN),
         ("4", "Pondérer la perte", "Poids inverse à la fréquence : de 0,42 (Good) à 4,72 (Stone)", RED)]
for i, (n, t1, t2, col) in enumerate(steps):
    x = 0.6 + i * 3.15
    box(s, x, 1.8, 2.75, 3.3)
    circle(s, x + 0.25, 2.05, 0.75, col, n, size=20)
    text(s, x + 0.25, 3.0, 2.3, 0.5, t1, size=19, bold=True)
    text(s, x + 0.25, 3.55, 2.3, 1.5, t2, size=14, color=MUTED)
    if i < 3:
        arrow(s, x + 2.8, 3.3, 0.3, 0.3)
box(s, 0.6, 5.5, 12.15, 1.3, fill=CARD)
text(s, 0.9, 5.6, 11.6, 1.1, [[("Pourquoi ces augmentations ? ", {"bold": True}),
                               ("La caméra est à la verticale : un objet peut apparaître dans n'importe quelle "
                                "orientation. Les variations de couleur restent faibles, car la couleur distingue "
                                "la terre, les feuilles et la pourriture.", {"color": MUTED})]],
     size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Seul le prétraitement est appliqué à la validation et au test, pour comparer les modèles sur exactement "
         "les mêmes images. La pondération rend une erreur sur une pierre environ 11 fois plus coûteuse "
         "qu'une erreur sur une pomme de terre saine.")

# ================================================================== 8. SmallCNN architecture
s = new_slide()
title(s, "Notre CNN : 4 blocs convolutifs, 1,17 million de paramètres")
blocks = [("Entrée", "3 × 64 × 64", MUTED), ("Bloc 1", "32 × 32 × 32", SOIL), ("Bloc 2", "64 × 16 × 16", SOIL),
          ("Bloc 3", "128 × 8 × 8", SOIL), ("Bloc 4", "256 × 4 × 4", SOIL), ("Sortie", "4 scores", RED)]
bw, gap = 1.75, 0.33
for i, (t1, t2, col) in enumerate(blocks):
    x = 0.6 + i * (bw + gap)
    b = box(s, x, 1.75, bw, 1.45, fill=col)
    text(s, x + 0.1, 1.85, bw - 0.2, 0.5, t1, size=17, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.4, bw - 0.2, 0.6, t2, size=14, color=WHITE, align=PP_ALIGN.CENTER)
    if i < len(blocks) - 1:
        arrow(s, x + bw + 0.04, 2.33, 0.25, 0.3)
caption(s, 0.6, 3.35, 12.15, "Chaque bloc : 2 × (convolution 3 × 3, BatchNorm, ReLU), puis MaxPool. "
                             "Sortie : moyenne globale, Dropout de 40 %, couche linéaire 256 → 4.")
params = [("AdamW + OneCycle", "taux d'apprentissage max. 0,001, weight decay 1e-4"),
          ("Perte pondérée", "CrossEntropy, lissage des étiquettes 0,05"),
          ("Arrêt anticipé", "40 époques max., stop après 10 sans progrès du F1 macro de validation"),
          ("Meilleure époque : 28", "arrêt à l'époque 38, F1 macro de validation 0,833")]
for i, (t1, t2) in enumerate(params):
    x = 0.6 + (i % 2) * 6.15
    y = 4.05 + (i // 2) * 1.45
    box(s, x, y, 6.0, 1.25)
    text(s, x + 0.3, y + 0.15, 5.4, 1.0, [[(t1, {"bold": True, "size": 17})], [(t2, {"color": MUTED})]],
         size=14, space=2)
notes(s, "Les images de 50 × 50 pixels sont agrandies à 64 × 64 pour permettre quatre réductions successives. "
         "Le modèle conservé est celui de la meilleure époque selon le F1-score macro de validation, qui donne "
         "le même poids aux quatre classes.")

# ================================================================== 9. SmallCNN résultats
s = new_slide()
title(s, "Notre CNN : 80,5 % d'exactitude sur le test")
image(s, "courbes_SmallCNN.png", 0.6, 1.4, 12.15, 3.6)
caption(s, 0.6, 5.0, 12.15, "Perte et F1 macro par époque (bleu : entraînement, orange : validation).")
for i, (big, lab, col) in enumerate([("0,833", "F1 macro en validation (220 images)", SOIL),
                                     ("165 / 205", "images de test bien classées (80,5 %)", SOIL),
                                     ("0,741", "F1 macro sur le test", RED)]):
    stat(s, 0.6 + i * 4.1, 5.45, 3.85, big, lab, color=col, h=1.45, big_size=30)
notes(s, "Les courbes de validation sont très irrégulières : avec 7 pierres en validation, une seule erreur fait "
         "varier le F1 macro de plusieurs points. Le F1 baisse nettement entre la validation et le test, "
         "en partie parce que le modèle a été choisi sur la validation.")

# ================================================================== 10. SmallCNN confusion
s = new_slide()
title(s, "Notre CNN confond les pommes de terre abîmées")
image(s, "confusion_SmallCNN_test.png", 0.3, 1.35, 6.6, 5.6)
rows = [(GREEN, "Plant : 27 / 27", "La couleur verte rend la classe facile"),
        (GOLD, "Good : 109 / 121", "Les pommes de terre saines sont bien reconnues"),
        (RED, "Damaged : 17 / 44", "14 classées saines, 13 classées comme pierres"),
        (GREY, "Stone : trop prédite", "27 prédictions pour seulement 13 pierres")]
for i, (col, t1, t2) in enumerate(rows):
    y = 1.65 + i * 1.3
    circle(s, 7.2, y + 0.12, 0.5, col)
    text(s, 7.95, y, 4.8, 1.15, [[(t1, {"bold": True, "size": 18})], [(t2, {"color": MUTED})]], size=15, space=2)
notes(s, "Les pommes de terre abîmées sont plus sombres et plus tachées, ce qui les rapproche des pierres. "
         "La forte pondération de la classe Stone pousse aussi le modèle à la prédire trop souvent. "
         "Pour une ligne de tri, c'est grave : une pomme de terre abîmée part à la vente ou aux déchets.")

# ================================================================== 11. ResNet-18
s = new_slide()
title(s, "ResNet-18 préentraîné : un affinage en deux phases")
phases = [("Phase 1 — 3 époques", "Réseau gelé, seule la nouvelle couche 512 → 4 apprend (taux 0,001)", MUTED),
          ("Phase 2 — 25 époques max.", "Tout le réseau est dégelé, taux plus faible (0,0002), OneCycle", SOIL)]
for i, (t1, t2, col) in enumerate(phases):
    x = 0.6 + i * 6.15
    box(s, x, 1.55, 6.0, 1.45, fill=col)
    text(s, x + 0.3, 1.7, 5.4, 1.2, [[(t1, {"bold": True, "size": 18})], [(t2, {"color": CREAM_TXT if i else WHITE})]],
         size=15, color=WHITE, space=3)
image(s, "courbes_resnet18.png", 0.6, 3.2, 12.15, 3.15)
caption(s, 0.6, 6.4, 12.15, "Pointillés : dégel du réseau. Meilleur F1 macro de validation 0,922 à l'époque 16, "
                            "arrêt à l'époque 26. Images agrandies à 128 × 128.")
notes(s, "Avec la tête seule, le F1 de validation plafonne vers 0,43 : les caractéristiques d'ImageNet ne suffisent "
         "pas telles quelles sur des images de 50 × 50. Après le dégel, le F1 dépasse 0,85 dès l'époque 10. "
         "Après l'époque 16, la perte de validation remonte : le modèle commence à surapprendre.")

# ================================================================== 12. ResNet résultats
s = new_slide()
title(s, "ResNet-18 : 84,9 % d'exactitude, F1 macro de 0,871")
image(s, "confusion_resnet18_test.png", 0.3, 1.35, 6.6, 5.6)
rows = [(RED, "Damaged : 35 / 44", "contre 17 / 44 pour notre CNN"),
        (GREY, "Stone : 12 / 13", "plus aucune pomme de terre abîmée prise pour une pierre"),
        (GREEN, "Plant : 27 / 27", "toujours parfaitement reconnue"),
        (GOLD, "Good → Damaged : 19", "la nouvelle erreur principale")]
for i, (col, t1, t2) in enumerate(rows):
    y = 1.65 + i * 1.3
    circle(s, 7.2, y + 0.12, 0.5, col)
    text(s, 7.95, y, 4.8, 1.15, [[(t1, {"bold": True, "size": 18})], [(t2, {"color": MUTED})]], size=15, space=2)
notes(s, "174 images de test sur 205 sont bien classées. La frontière entre pommes de terre saines et abîmées "
         "reste la principale source d'erreurs, mais dans les deux sens : 19 saines prises pour abîmées, "
         "9 abîmées prises pour saines.")

# ================================================================== 13. Comparaison
s = new_slide()
title(s, "Le préentraînement aide surtout les classes difficiles")
cd = CategoryChartData()
cd.categories = ["Good", "Damaged", "Plant", "Stone"]
cd.add_series("Notre CNN", (0.893, 0.472, 1.0, 0.6))
cd.add_series("ResNet-18", (0.866, 0.714, 0.982, 0.923))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.45), Inches(7.4), Inches(5.4), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "F1-score par classe sur le test (205 images)"
tp = ch.chart_title.text_frame.paragraphs[0].runs[0].font
tp.size, tp.bold, tp.name = Pt(14), True, BODY
tp.color.rgb = rgb(TEXT)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(13), BODY
pl = ch.plots[0]
pl.gap_width, pl.overlap = 70, -10
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked = "0.00", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.name = Pt(12), BODY
dl.font.color.rgb = rgb(TEXT)
for ser, col in zip(pl.series, (GREEN, RED)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.1, 0
va.visible = False
va.has_major_gridlines = False
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(14), BODY
ca.tick_labels.font.color.rgb = rgb(TEXT)
table(s, 8.35, 1.6, 4.4, [["Test", "CNN", "ResNet-18"],
                          ["Exactitude", "80,5 %", "84,9 %"],
                          ["Exact. équilibrée", "80,3 %", "88,6 %"],
                          ["F1 macro", "0,741", "0,871"],
                          ["Paramètres", "1,17 M", "11,2 M"],
                          ["Taille d'entrée", "64 × 64", "128 × 128"]],
      [1.85, 1.15, 1.4], size=14, row_h=0.5)
box(s, 8.35, 4.9, 4.4, 1.95)
text(s, 8.6, 5.0, 3.9, 1.75, [[("+0,13", {"bold": True, "size": 30, "font": HEAD, "color": SOIL})],
                              [("de F1 macro, surtout sur Damaged et Stone, pour 10 fois plus de paramètres",
                                {"color": CREAM_TXT})]], size=14, space=2, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "L'exactitude ne gagne que 4,4 points, mais le F1 macro et l'exactitude équilibrée progressent beaucoup "
         "plus, car le gain porte sur les classes minoritaires. En contrepartie, le ResNet-18 est dix fois plus "
         "gros et travaille sur des images quatre fois plus grandes : un coût à considérer pour du tri en temps réel.")

# ================================================================== 14. Photos perso : présentation
s = new_slide()
title(s, "Nos photos : un tout autre domaine")
image(s, "perso_scene_0267_brut.png", 0.45, 1.3, 4.3, 5.75)
steps = [("1", "Détecter", "Seuillage de couleur sur le plan de travail sombre"),
         ("2", "Recadrer", "Un carré autour de chaque objet"),
         ("3", "Réduire", "À 50 × 50 pixels, comme le dataset")]
for i, (n, t1, t2) in enumerate(steps):
    x = 5.1 + i * 2.6
    box(s, x, 1.6, 2.4, 2.25)
    circle(s, x + 0.2, 1.8, 0.55, SOIL, n, size=16)
    text(s, x + 0.2, 2.5, 2.05, 0.45, t1, size=17, bold=True)
    text(s, x + 0.2, 2.95, 2.05, 0.9, t2, size=13, color=MUTED)
stat(s, 5.1, 4.2, 3.75, "13", "photos d'un seul objet, étiquetées à l'œil : 8 Good, 2 Damaged, 3 Plant", h=1.75,
     big_size=34)
stat(s, 9.0, 4.2, 3.75, "81", "objets détectés dans 7 scènes : 64 pommes de terre, 17 feuilles", h=1.75,
     big_size=34)
caption(s, 5.1, 6.15, 7.65, "Photos de téléphone, cuisine, éclairage de la pièce. Pommes de terre lavées, "
                            "feuilles de salade, pas de pierres.")
notes(s, "Les modèles attendent une imagette de 50 × 50 centrée sur un objet. Le script evaluer_photos_perso.py "
         "détecte chaque objet, le recadre et le réduit. Dans les scènes, nous évaluons seulement le groupe : "
         "pomme de terre ou plante, car nous ne savons pas si chaque tubercule est sain ou abîmé.")

# ================================================================== 15. Échec brut
s = new_slide()
title(s, "Sans adaptation, les deux modèles échouent")
image(s, "perso_objets_seuls.png", 0.6, 1.35, 12.15, 3.6)
cards = [("0 / 13", "Notre CNN : presque tout classé comme pierre", RED),
         ("3 / 13", "ResNet-18 : les pommes de terre saines prises pour abîmées", RED),
         ("6 / 17", "feuilles reconnues comme plantes par le ResNet-18 dans les scènes", RED)]
for i, (big, lab, col) in enumerate(cards):
    stat(s, 0.6 + i * 4.1, 5.3, 3.85, big, lab, color=col, h=1.6, big_size=32)
notes(s, "Sur les 13 photos d'un seul objet, notre CNN n'en reconnaît aucune et le ResNet-18 seulement 3. "
         "Utiliser la photo entière, sans recadrage, ne change rien. Dans les scènes, le ResNet-18 place 86 % des "
         "objets dans le bon groupe, mais classe 46 pommes de terre sur 64 comme abîmées.")

# ================================================================== 16. Ajustement des couleurs
s = new_slide()
title(s, "Ajuster les couleurs suffit au ResNet-18")
image(s, "perso_scene_0267_brut.png", 0.45, 1.3, 2.95, 3.95)
image(s, "perso_scene_0267_couleurs.png", 3.55, 1.3, 2.95, 3.95)
caption(s, 0.45, 5.3, 6.05, "Scène 0267, avant / après. Cadres : vert = Good, rouge = Damaged, bleu = Plant.")
box(s, 0.45, 5.85, 6.05, 1.05, fill=CARD)
text(s, 0.7, 5.85, 5.6, 1.05, "Pour chaque canal RGB, on ramène la moyenne et l'écart-type de l'imagette à ceux "
                              "des images d'entraînement. Aucune étiquette n'est utilisée.",
     size=14, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
table(s, 6.9, 1.45, 5.85, [["13 photos d'un seul objet", "CNN", "ResNet-18"],
                           ["Couleurs d'origine", "0 / 13", "3 / 13"],
                           ["Couleurs ajustées", "0 / 13", "12 / 13"]],
      [3.05, 1.2, 1.6], size=15, row_h=0.55, highlight={(2, 2)})
table(s, 6.9, 3.4, 5.85, [["81 objets : bon groupe", "CNN", "ResNet-18"],
                          ["Couleurs d'origine", "32 %", "86 %"],
                          ["Couleurs ajustées", "80 %", "95 %"]],
      [3.05, 1.2, 1.6], size=15, row_h=0.55, highlight={(2, 2)})
box(s, 6.9, 5.35, 5.85, 1.55, fill=SOIL)
text(s, 7.2, 5.35, 5.3, 1.55, [[("La couleur est la cause principale de l'échec. ", {"bold": True, "color": WHITE}),
                                ("Le ResNet-18 devient robuste, notre CNN reste peu fiable.",
                                 {"color": CREAM_TXT})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Nos photos sont bien plus claires et plus jaunes que les images du tapis, dont la couleur moyenne est un "
         "gris sombre. Après correction, le ResNet-18 reconnaît les 3 feuilles, les 2 pommes de terre abîmées et 7 "
         "saines sur 8, et classe les 17 feuilles des scènes comme des plantes. Attention : un seul essai, évalué "
         "sur ces mêmes 20 photos, avec des étiquettes attribuées à l'œil.")

# ================================================================== 17. Limites
s = new_slide()
title(s, "Des conclusions à nuancer")
lims = [("Petit test", "205 images, dont 13 pierres et 27 plantes : de faibles écarts ne sont pas significatifs"),
        ("Un seul découpage", "Une validation croisée à 5 plis est prévue dans le code, mais pas exploitée"),
        ("Lavées / non lavées", "Notre découpage ne permet plus de comparer ces deux conditions"),
        ("Photos personnelles", "13 photos, étiquetées à l'œil ; correction des couleurs testée sur ces mêmes photos")]
for i, (t1, t2) in enumerate(lims):
    x = 0.6 + (i % 2) * 6.15
    y = 1.6 + (i // 2) * 2.65
    box(s, x, y, 6.0, 2.4)
    circle(s, x + 0.3, y + 0.3, 0.6, [GREY, SOIL, GREEN, RED][i], str(i + 1), size=16)
    text(s, x + 1.15, y + 0.3, 4.6, 0.6, t1, size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.15, y + 1.0, 4.6, 1.3, t2, size=15, color=MUTED)
notes(s, "D'autres limites tiennent à la tâche elle-même : la caméra ne voit qu'une face de l'objet, un objet voisin "
         "apparaît souvent sur les bords de l'image, et un petit défaut ne couvre que quelques pixels à 50 × 50.")

# ================================================================== 18. Conclusion
s = new_slide()
title(s, "Ce qu'il faut retenir")
keys = [("4 145 → 755", "Le nettoyage était indispensable : sans lui, des scores fortement surestimés"),
        ("0,871", "F1 macro du ResNet-18 sur le test, contre 0,741 pour notre CNN"),
        ("12 / 13", "Sur nos photos, avec les couleurs ajustées : la prise de vue compte autant que le modèle")]
for i, (big, lab) in enumerate(keys):
    x = 0.6 + i * 4.1
    text(s, x, 1.75, 3.85, 1.0, big, size=40, font=HEAD, bold=True, color=[RED, RED, RED][i])
    text(s, x, 2.85, 3.6, 1.6, lab, size=16, color=MUTED)
text(s, 0.6, 4.75, 12.1, 0.5, "Pour aller plus loin", size=20, bold=True, color=SOIL)
text(s, 0.6, 5.3, 12.1, 1.6, ["Plus d'objets distincts, surtout des pierres et des pommes de terre abîmées",
                              "Plusieurs vues de chaque objet pour voir toutes ses faces",
                              "Augmentations de couleur plus fortes, ou quelques images des nouvelles conditions"],
     size=16, color=MUTED, bullets=True, space=4)
notes(s, "En résumé : l'analyse des données a été l'étape la plus importante. Le préentraînement améliore surtout "
         "les classes difficiles et la robustesse, mais un modèle de tri doit être adapté aux conditions de prise "
         "de vue où il sera utilisé. Merci, nous sommes prêts pour vos questions.")

# ================================================================== Numéros de diapositive
def slide_number(slide, dark):
    """Champ « numéro de diapositive » (mis à jour automatiquement par PowerPoint)."""
    tb = slide.shapes.add_textbox(Inches(11.95), Inches(6.98), Inches(0.8), Inches(0.32))
    tb.name = "Numéro de diapositive"
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = p._p.makeelement(qn("a:fld"), {"id": "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", "type": "slidenum"})
    rPr = fld.makeelement(qn("a:rPr"), {"lang": "fr-FR", "sz": "1200"})
    fill = rPr.makeelement(qn("a:solidFill"), {})
    fill.append(fill.makeelement(qn("a:srgbClr"), {"val": CREAM_TXT if dark else MUTED}))
    rPr.append(fill)
    rPr.append(rPr.makeelement(qn("a:latin"), {"typeface": BODY}))
    fld.append(rPr)
    t = fld.makeelement(qn("a:t"), {})
    t.text = str(prs.slides.index(slide) + 1)
    fld.append(t)
    p._p.append(fld)


for i, sl in enumerate(prs.slides):
    if i > 0:   # pas de numéro sur la diapositive de titre
        slide_number(sl, dark=False)

prs.core_properties.title = "Tri automatique de pommes de terre"
prs.core_properties.author = "Kenan Le Mouel, Antoine Bertucat, Matthieu Castetz"
prs.save(OUT)
print("Écrit :", OUT)
