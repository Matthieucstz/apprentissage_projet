
#set page(
  paper: "a4",
  margin: 2.5cm,
)

#set text(
  lang: "fr",
  size: 11pt,
)

#set heading(numbering: "1.1")

// Page de titre
#grid(
  columns: (1fr, 1fr),
  // gutter: auto,
  [
    #align(horizon + left)[
      #image("images/Logo_DIM20.jpg")
    ]
  ],
  [
    #align(horizon + right)[
      //#image("")
    ]
  ],
)

#v(4cm)

#align(center)[
  #text(size: 20pt, weight: "bold")[
    8INF883 — Projet
  ]

  #v(1cm)

  #text(size: 16pt)[
    Tri automatique de pommes de terre avec le Potatoes Dataset
  ]

  #v(1cm)

  Rapport de projet
]

#v(1fr)

// Encart des auteurs, en bas de la page de titre
#align(left)[
    #text(weight: "bold")[Étudiants :]

    Matthieu Castetz \
    Antoine Bertucat \
    Kénan Le Mouel
]

// Numérotation à partir de la table des matières (rien sur la page de titre)
#set page(numbering: "1")
#counter(page).update(1)

// Table des matières
#outline(title: [Table des matières])

#pagebreak()

= Introduction

L'objectif de ce projet est de développer et de comparer des modèles capables de trier automatiquement les objets qui défilent sur une ligne de tri de pommes de terre. Pour cela, nous utilisons le Potatoes Dataset, qui contient quatre catégories : les pommes de terre saines (_Good_), les pommes de terre abîmées (_Damaged_), les résidus végétaux (_Plant_) et les pierres ou mottes de terre (_Stone_).

Nous comparons un réseau de neurones convolutif (CNN) entraîné à partir de zéro avec un ResNet-18 préentraîné sur ImageNet, que nous affinons sur nos données.

Avant l'entraînement, nous analysons et nettoyons les données. Cette étape s'est révélée décisive : le jeu de données contient un très grand nombre de doublons, présents à la fois dans l'ensemble d'entraînement et dans les ensembles de test officiels. Nous évaluons ensuite les modèles sur un découpage sans fuite de données, puis sur nos propres photos de pommes de terre, prises dans des conditions très différentes.

= Présentation et analyse du Potatoes Dataset

Le Potatoes Dataset a été publié en 2025 par l'Université de Pardubice (licence CC BY 4.0, DOI 10.5281/zenodo.17494608). Les images ont été prises par une caméra industrielle Basler placée à la verticale au-dessus d'un tapis de tri, dans des conditions réelles d'après-récolte. Le jeu de données mélange des pommes de terre lavées et non lavées, ainsi que des objets parasites (pierres, mottes, feuilles) qu'on retrouve naturellement sur une ligne de tri.

Chaque image est un fichier BMP de 50 × 50 pixels, centré sur un seul objet. Le jeu de données contient 4 145 fichiers, répartis en un ensemble d'entraînement, un ensemble de validation et trois ensembles de test : `test1` (pommes de terre lavées), `test2` (non lavées) et `test3` (mélange des deux).

== Répartition des classes

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (x, y) => if x == 0 { left } else { right },
    inset: 6pt,

    table.header([*Ensemble officiel*], [*Good*], [*Damaged*], [*Plant*], [*Stone*], [*Total*]),

    [train], [802], [724], [604], [568], [2 698],
    [val], [174], [154], [130], [122], [580],
    [test1 (lavées)], [87], [77], [65], [61], [290],
    [test2 (non lavées)], [87], [77], [65], [61], [290],
    [test3 (mélange)], [86], [76], [65], [60], [287],
    [*Total*], [*1 236*], [*1 108*], [*929*], [*872*], [*4 145*],
  ),
  caption: [Répartition officielle des fichiers du Potatoes Dataset.],
) <tab-repartition-officielle>

À première vue, les classes sont assez équilibrées : la classe la plus représentée (_Good_, 1 236 fichiers) n'a que 1,4 fois plus de fichiers que la moins représentée (_Stone_, 872 fichiers). Nous verrons cependant que cet équilibre est trompeur, car il repose en grande partie sur des copies des mêmes images.

Comme les classes deviennent déséquilibrées après le nettoyage, nous utilisons le F1-score macro en complément de l'accuracy. Cette métrique accorde le même poids à chaque classe, indépendamment du nombre d'images qu'elle contient.

== Inspection visuelle

Nous avons affiché des images tirées aléatoirement dans chaque classe :

#figure(
  image("images/exemples_potatoes.png", width: 95%),
  caption: [Exemples d'images des quatre classes du Potatoes Dataset (50 × 50 pixels).],
) <fig-exemples>

Cette observation met en évidence plusieurs caractéristiques visuelles :

- *Good* : des tubercules entiers, de couleur beige à brune, avec parfois des traces de terre
- *Damaged* : des tubercules coupés, pourris ou malades, avec des taches sombres, des zones verdâtres ou des entailles
- *Plant* : des feuilles et des fanes vertes, très faciles à distinguer par leur couleur
- *Stone* : des pierres et des mottes, grises ou brunes, dont la forme et la taille rappellent parfois une pomme de terre

Plusieurs points rendent la tâche difficile. Les images sont très petites (50 × 50 pixels) et souvent floues, à cause du mouvement du tapis. Un objet voisin apparaît souvent sur les bords de l'image. Enfin, certains défauts d'une pomme de terre abîmée sont minuscules, ou se trouvent sur la face qui n'est pas visible par la caméra. La distinction entre _Good_ et _Damaged_ sera donc probablement la plus difficile. À l'inverse, la couleur verte des résidus végétaux devrait rendre la classe _Plant_ facile à reconnaître.

On remarque aussi que deux images de la classe _Stone_ sont identiques (cinquième et sixième images de la dernière ligne). Cette observation nous a poussés à vérifier les doublons.

== Vérification des doublons exacts

Si une même image apparaît à la fois dans l'ensemble d'entraînement et dans l'ensemble de test, le réseau peut reconnaître une image qu'il a déjà vue sans avoir appris à classer de nouveaux objets. Nous avons donc calculé l'empreinte MD5 de chaque fichier pour repérer les fichiers strictement identiques.

Le résultat est frappant : les 4 145 fichiers ne correspondent qu'à 1 294 images différentes. Plus des deux tiers des fichiers sont donc des copies. Certaines images sont présentes jusqu'à 25 fois dans le jeu de données. Aucune image n'apparaît en revanche avec deux étiquettes différentes : il n'y a donc pas de problème d'étiquetage.

Ces copies traversent les ensembles officiels. Nous avons mesuré la part des images de chaque ensemble qui se trouvent déjà, à l'identique, dans l'ensemble d'entraînement :

#figure(
  table(
    columns: (2fr, 1fr),
    align: (left, right),
    inset: 8pt,

    table.header([*Ensemble officiel*], [*Images déjà présentes dans train*]),

    [val], [77.8 %],
    [test1 (lavées)], [85.5 %],
    [test2 (non lavées)], [75.2 %],
    [test3 (mélange)], [79.4 %],
  ),
  caption: [Fuite de données entre l'ensemble d'entraînement officiel et les autres ensembles.],
) <tab-fuite>

Entre 75 et 86 % des images de test officielles sont donc déjà dans l'ensemble d'entraînement. Un modèle évalué sur ce découpage serait jugé en grande partie sur des images qu'il a apprises par cœur, et ses scores seraient fortement surestimés. Nous avons donc décidé de ne pas utiliser le découpage officiel, et de refaire notre propre découpage à partir des images uniques.

== Vérification des quasi-doublons

Le MD5 ne repère que les fichiers strictement identiques. Or, sur une ligne de tri, un même objet peut être photographié plusieurs fois, par exemple dans une autre orientation, ou après un léger déplacement sur le tapis. Ces images sont différentes au niveau des fichiers, mais elles montrent le même objet.

Nous avons donc utilisé un hachage perceptuel (pHash), qui compare approximativement le contenu visuel des images. Comme la caméra est placée à la verticale au-dessus du tapis, un objet peut apparaître dans n'importe quelle orientation. Nous comparons donc chaque image avec les huit orientations de chaque autre image (quatre rotations de 90°, avec et sans retournement). Deux images sont considérées comme des quasi-doublons si leurs empreintes diffèrent d'au plus 2 bits sur 64. Nous avons choisi un seuil faible, car les images de 50 × 50 pixels se ressemblent beaucoup : un seuil plus élevé aurait regroupé des objets différents.

Nous avons trouvé 1 458 paires de quasi-doublons, toutes à l'intérieur d'une même classe. Aucune paire ne relie deux classes différentes. Nous avons ensuite regroupé les quasi-doublons de proche en proche : si A ressemble à B et que B ressemble à C, les trois images sont considérées comme le même objet. Nous obtenons ainsi 755 objets distincts, dont 147 sont représentés par plusieurs images (686 images au total).

#figure(
  image("images/quasi_doublons.png", width: 100%),
  caption: [Exemples de paires de quasi-doublons détectées par le pHash.],
) <fig-quasi-doublons>

L'inspection visuelle de ces paires confirme qu'il s'agit bien du même objet, parfois tourné ou légèrement recadré. Le pHash reste cependant une méthode approximative, et nous n'avons pas pu vérifier à l'œil les 1 458 paires.

Nous n'avons pas supprimé ces quasi-doublons, car ils montrent le même objet sous des angles légèrement différents, ce qui peut aider l'apprentissage. Nous les avons plutôt utilisés pour que toutes les images d'un même objet se retrouvent dans le même ensemble lors du découpage.

Le bilan du nettoyage est donc :

#figure(
  image("images/repartition_potatoes.png", width: 100%),
  caption: [Effectifs par classe avant et après la déduplication (à gauche), et répartition des images uniques entre les trois ensembles (à droite).],
) <fig-repartition>

La déduplication change profondément le jeu de données. Il ne reste que 66 images uniques de pierres (43 objets) et 189 images de résidus végétaux (44 objets), contre 776 images de pommes de terre saines (558 objets). Les classes, qui semblaient équilibrées, sont en réalité fortement déséquilibrées : _Good_ représente désormais 60 % des images.

== Séparation du dataset

Pour que tous les modèles utilisent exactement les mêmes données, nous avons réparti les images uniques en trois ensembles (train, validation et test) selon les proportions 70 % / 15 % / 15 %.

Le découpage se fait par objet et non par image : toutes les images d'un même groupe de quasi-doublons sont placées dans le même ensemble. Nous évitons ainsi qu'un objet vu pendant l'entraînement réapparaisse, sous un autre angle, dans l'ensemble de test. Nous avons vérifié qu'aucun objet n'est partagé entre deux ensembles.

La séparation est stratifiée par classe, pour conserver à peu près les mêmes proportions de chaque classe dans les trois ensembles. Nous obtenons 869 images d'entraînement, 220 de validation et 205 de test (@fig-repartition, à droite).

La classe _Stone_ reste très peu représentée : 46 images d'entraînement, 7 de validation et 13 de test. Les scores obtenus sur cette classe seront donc à interpréter avec prudence.

Ce découpage a un inconvénient : il ne permet plus de séparer les pommes de terre lavées et non lavées. En effet, une grande partie des images uniques (889 sur 1 294) n'apparaît que dans les ensembles officiels train et val, où ces deux cas sont mélangés.

== Prétraitement et augmentation des images

Avant de construire le premier CNN, il faut préparer les images pour qu'elles puissent être utilisées par PyTorch. Nous distinguons deux opérations :

  - Le prétraitement, qui transforme les images dans un format compatible avec le réseau : redimensionnement (64 × 64 pixels pour notre CNN, 128 × 128 pour le ResNet-18) et normalisation des pixels avec la moyenne et l'écart-type d'ImageNet.
  - L'augmentation de données, qui crée différentes versions d'une image d'entraînement à chaque époque.

Comme la caméra est à la verticale du tapis, un objet peut apparaître dans n'importe quelle orientation. Nous appliquons donc des retournements horizontaux et verticaux, des rotations de 90°, ainsi qu'une petite transformation affine (rotation de 15° au plus, translation de 8 % et zoom de 0,9 à 1,1). Nous modifions aussi légèrement la luminosité, le contraste et la saturation. Ces variations de couleur restent faibles, car la couleur est un indice important pour distinguer la terre, les feuilles et la pourriture.

Pour la validation et le test, seul le prétraitement est appliqué, afin d'obtenir toujours la même image et de comparer les modèles de manière fiable.

= CNN entraîné à partir de zéro

== Conception de l'architecture

Après avoir préparé les données, nous avons développé notre propre réseau de neurones convolutif avec PyTorch, sans utiliser de modèle préentraîné. Ce réseau, nommé `SmallCNN`, est défini dans le fichier `entrainement_smallCNN.py`.

Il se compose de quatre blocs convolutifs. Chaque bloc applique deux convolutions 3 × 3, chacune suivie d'une normalisation par lot (BatchNorm) et d'une activation ReLU, puis un MaxPooling qui divise par deux les dimensions spatiales. Le nombre de filtres double d'un bloc à l'autre : 32, 64, 128, puis 256.

Les images d'origine ne font que 50 × 50 pixels. Nous les agrandissons à 64 × 64 pixels, ce qui permet d'appliquer quatre MaxPooling successifs tout en conservant des cartes de caractéristiques de 4 × 4 pixels à la sortie du dernier bloc.

Ces cartes passent ensuite dans une couche de global average pooling, qui résume chacune d'elles en une valeur. Le classifieur applique un Dropout de 40 %, pour limiter le surapprentissage, puis une couche linéaire de 256 vers 4 sorties.

Notre CNN comporte au total 1 174 244 paramètres entraînables. Les quatre valeurs en sortie sont des scores associés aux quatre classes.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, right),
    inset: 8pt,

    table.header(
      [*Étape*],
      [*Opérations*],
      [*Dimensions en sortie*],
    ),

    [Entrée], [Image RGB redimensionnée], [3 × 64 × 64],
    [Bloc 1], [2 × (Conv 32, BatchNorm, ReLU), MaxPool], [32 × 32 × 32],
    [Bloc 2], [2 × (Conv 64, BatchNorm, ReLU), MaxPool], [64 × 16 × 16],
    [Bloc 3], [2 × (Conv 128, BatchNorm, ReLU), MaxPool], [128 × 8 × 8],
    [Bloc 4], [2 × (Conv 256, BatchNorm, ReLU), MaxPool], [256 × 4 × 4],
    [Réduction], [Global average pooling], [256 valeurs],
    [Classification], [Dropout (40 %) et couche linéaire], [4 scores],
  ),
  caption: [Architecture de notre CNN (`SmallCNN`).],
) <tab-archi-cnn>

== Entraînement du modèle

Pour entraîner le CNN, nous avons utilisé les 869 images d'entraînement et les 220 images de validation issues de notre découpage, par mini-batchs de 64 images.

*Fonction de perte.* Nous utilisons la fonction de perte CrossEntropyLoss, adaptée à un problème de classification en 4 classes. Pour compenser le déséquilibre des classes, chaque classe est pondérée par l'inverse de sa fréquence dans l'ensemble d'entraînement. Une erreur sur une pierre (poids 4.72) coûte ainsi environ 11 fois plus cher qu'une erreur sur une pomme de terre saine (poids 0.42). Nous ajoutons aussi un léger lissage des étiquettes (`label_smoothing=0.05`), qui limite la sur-confiance du modèle.

*Optimiseur.* Nous utilisons l'optimiseur AdamW, avec une régularisation `weight_decay=1e-4`. Le taux d'apprentissage suit une politique « OneCycle » : il augmente progressivement jusqu'à 0.001, puis diminue jusqu'à la fin de l'entraînement.

*Arrêt anticipé.* Nous avons fixé un maximum de 40 époques, avec un arrêt anticipé lorsque le F1-score macro de validation ne s'améliore plus pendant 10 époques consécutives. Nous conservons les poids de l'époque qui obtient le meilleur F1-score macro de validation. Nous avons choisi cette métrique plutôt que la perte, car elle accorde la même importance aux quatre classes, même aux moins représentées.

L'entraînement s'est arrêté après 38 époques. Le meilleur F1-score macro de validation (0.833) a été obtenu à l'époque 28.

#figure(
  image("images/courbes_SmallCNN.png", width: 100%),
  caption: [
    Évolution de la perte et du F1-score macro
    sur les ensembles d'entraînement et de validation.
  ],
) <fig-courbes-cnn>

Les courbes de validation sont très irrégulières, surtout pendant les 30 premières époques. Cela s'explique en partie par la petite taille de l'ensemble de validation : avec seulement 7 pierres et 35 résidus végétaux, une seule image mal classée fait varier nettement le F1-score macro. Les courbes se stabilisent à la fin de l'entraînement, lorsque le taux d'apprentissage devient faible. L'écart entre l'entraînement et la validation reste modéré, ce qui ne montre pas de surapprentissage marqué.

== Résultats du modèle

Une fois le modèle sélectionné, nous l'avons évalué sur les 205 images de test de notre découpage :

#figure(
  table(
    columns: (3fr, 1fr, 1fr),
    align: (left, right, right),
    inset: 8pt,

    table.header(
      [*Métrique*],
      [*Validation*],
      [*Test*],
    ),

    [Images correctement classées], [195 / 220], [165 / 205],
    [Accuracy], [88.6 %], [80.5 %],
    [Accuracy équilibrée], [86.5 %], [80.3 %],
    [F1-score macro], [0.833], [0.741],
  ),
  caption: [Performances de notre CNN sur la validation et sur le test.],
) <tab-results-cnn>

Le réseau classe correctement environ quatre images de test sur cinq. Le F1-score macro baisse nettement entre la validation et le test (de 0.833 à 0.741). Comme le modèle a été choisi d'après la validation, son score de validation est légèrement optimiste. Mais la petite taille des classes rares joue aussi : le test contient 13 pierres, contre 7 en validation.

#figure(
  image("images/confusion_SmallCNN_test.png", width: 70%),
  caption: [Matrice de confusion de notre CNN sur le test.],
) <fig-matrice-cnn>

Les résidus végétaux sont parfaitement reconnus (27 sur 27), ce qui confirme que leur couleur verte les rend faciles à identifier. Les pommes de terre saines sont aussi bien reconnues (109 sur 121).

La classe _Damaged_ pose en revanche un vrai problème : seules 17 pommes de terre abîmées sur 44 sont correctement classées. 14 d'entre elles sont classées comme saines, et 13 comme des pierres. Les pommes de terre abîmées sont souvent plus sombres et plus tachées que les saines, ce qui peut les rapprocher visuellement des pierres et des mottes de terre. La forte pondération de la classe _Stone_ dans la perte pousse aussi le modèle à prédire cette classe plus souvent : 27 images sont prédites comme des pierres, alors que le test n'en contient que 13.

#figure(
  image("images/f1_par_classe_potatoes.png", width: 85%),
  caption: [
    F1-score par classe de nos deux modèles
    sur les 205 images de test.
  ],
) <fig-f1>

Le F1-score par classe (@fig-f1) résume ces observations : 1.00 pour _Plant_ et 0.89 pour _Good_, mais seulement 0.60 pour _Stone_ et 0.47 pour _Damaged_. Pour une ligne de tri, cette faiblesse est importante : une pomme de terre abîmée classée comme saine serait envoyée à la vente, et une pomme de terre abîmée classée comme pierre serait jetée avec les déchets.

= Transfert d'apprentissage avec ResNet-18

== Choix du réseau et adaptation

Nous utilisons ensuite un ResNet-18 préentraîné sur ImageNet, disponible dans torchvision. Ce réseau compte environ 11,2 millions de paramètres, soit environ 10 fois plus que notre CNN. Il reste toutefois l'un des plus légers de la famille ResNet. Son code (`fineTunning.py`) permet aussi d'utiliser MobileNetV3-Small ou EfficientNet-B0, mais nous n'avons retenu que le ResNet-18 pour ce rapport.

La dernière couche linéaire du réseau (512 entrées, 1 000 sorties ImageNet) est remplacée par une couche à 4 sorties, initialisée aléatoirement, qui compte 2 052 paramètres. Les images sont agrandies à 128 × 128 pixels : à 64 × 64 pixels, les cinq réductions successives du ResNet-18 ne laisseraient qu'une carte de 2 × 2 pixels à la sortie du réseau.

Nous utilisons les mêmes données, les mêmes augmentations, la même fonction de perte pondérée et le même critère de sélection (meilleur F1-score macro de validation) que pour notre CNN.

== Entraînement en deux phases

*Phase 1 : entraînement de la tête.* Nous gelons d'abord tous les paramètres du réseau, sauf ceux de la nouvelle couche (`requires_grad = False`), et entraînons uniquement la tête pendant 3 époques, avec un taux d'apprentissage de 0.001. L'objectif est d'éviter que les gradients d'une tête aléatoire ne détériorent les poids préentraînés au début de l'affinage.

*Phase 2 : affinage du réseau complet.* Nous dégelons ensuite tous les paramètres, et entraînons le réseau complet pendant 25 époques au plus, avec un taux d'apprentissage maximal plus faible (0.0002) et la même politique OneCycle. Le taux plus faible permet d'adapter les caractéristiques apprises sur ImageNet sans les modifier trop brusquement.

#figure(
  image("images/courbes_resnet18.png", width: 100%),
  caption: [
    Évolution de la perte et du F1-score macro du ResNet-18.
    La ligne pointillée marque le dégel du réseau.
  ],
) <fig-courbes-resnet>

Pendant la phase 1, le F1-score de validation reste faible (environ 0.43 après 3 époques). Les caractéristiques d'ImageNet, apprises sur des photos de grande taille, ne suffisent pas à séparer nos classes sur des images de 50 × 50 pixels. Le F1-score progresse en revanche très vite après le dégel, et dépasse 0.85 dès l'époque 10.

Le meilleur F1-score macro de validation (0.922) est obtenu à l'époque 16 (treizième époque d'affinage). L'entraînement s'arrête ensuite à l'époque 26, après 10 époques sans amélioration. À partir de l'époque 16, la perte d'entraînement continue de baisser alors que la perte de validation remonte légèrement : le modèle commence à surapprendre, ce qui justifie l'arrêt anticipé.

== Résultats du modèle

#figure(
  table(
    columns: (3fr, 1fr, 1fr),
    align: (left, right, right),
    inset: 8pt,

    table.header(
      [*Métrique*],
      [*Validation*],
      [*Test*],
    ),

    [Images correctement classées], [199 / 220], [174 / 205],
    [Accuracy], [90.5 %], [84.9 %],
    [Accuracy équilibrée], [94.0 %], [88.6 %],
    [F1-score macro], [0.922], [0.871],
  ),
  caption: [Performances du ResNet-18 affiné sur la validation et sur le test.],
) <tab-results-resnet>

#figure(
  image("images/confusion_resnet18_test.png", width: 70%),
  caption: [Matrice de confusion du ResNet-18 affiné sur le test.],
) <fig-matrice-resnet>

Le ResNet-18 reconnaît beaucoup mieux les pommes de terre abîmées : 35 sur 44, contre 17 pour notre CNN. Il ne confond plus les pommes de terre abîmées avec les pierres, et reconnaît 12 pierres sur 13. En contrepartie, il classe 19 pommes de terre saines comme abîmées. Sa principale erreur concerne donc désormais la frontière entre _Good_ et _Damaged_, dans les deux sens.

= Comparaison des modèles

== Comparaison des performances

Le @tab-comparaison-modeles regroupe les résultats de nos deux modèles, sur les mêmes 205 images de test.

#figure(
  table(
    columns: (1fr, 2.2cm, 2.3cm, 1.5cm, 1.7cm, 1.5cm),
    align: (x, y) => if y < 2 { center + horizon } else if x == 0 { left } else { right },
    inset: 5pt,

    table.header(
      table.cell(rowspan: 2)[*Modèle*],
      table.cell(rowspan: 2)[*Paramètres*],
      table.cell(rowspan: 2)[*Taille d'entrée*],
      table.cell(colspan: 3)[*Test*],
      [*Exact.*], [*Exact. équil.*], [*F1 macro*],
    ),

    [CNN à partir de zéro], [1 174 244], [64 × 64], [80.5 %], [80.3 %], [0.741],
    [ResNet-18 affiné], [11 178 564], [128 × 128], [84.9 %], [88.6 %], [0.871],
  ),
  caption: [Comparaison des deux modèles sur le test.],
) <tab-comparaison-modeles>

Le préentraînement sur ImageNet apporte un gain net. L'exactitude de test gagne 4.4 points (9 images de plus sur 205), mais le F1-score macro progresse beaucoup plus, de 0.741 à 0.871. Ce gain se concentre sur les classes minoritaires, ce que confirme l'exactitude équilibrée (+8.3 points).

Ce gain a un coût : le ResNet-18 compte environ 10 fois plus de paramètres que notre CNN, et travaille sur des images quatre fois plus grandes. Pour une ligne de tri industrielle, où chaque objet doit être classé en temps réel, ce coût de calcul serait à prendre en compte.

== Analyse des différences

Les deux modèles ne font pas les mêmes erreurs (@fig-matrice-cnn, @fig-matrice-resnet et @fig-f1) :

- *Plant* : les deux modèles reconnaissent les 27 résidus végétaux du test. Cette classe est facile grâce à sa couleur.
- *Stone* : le F1-score passe de 0.60 à 0.92. Notre CNN prédit trop souvent cette classe (27 prédictions pour 13 pierres), alors que le ResNet-18 ne commet que deux erreurs sur cette classe.
- *Damaged* : le F1-score passe de 0.47 à 0.71. Le ResNet-18 manque 9 pommes de terre abîmées sur 44, contre 27 pour notre CNN.
- *Good* : le F1-score baisse légèrement, de 0.89 à 0.87, car le ResNet-18 classe plus souvent des pommes de terre saines comme abîmées (19 contre 10).

Le ResNet-18 semble donc mieux exploiter les détails de texture qui distinguent une tache de pourriture d'une simple trace de terre, ou une pomme de terre sombre d'une pierre. Ces détails sont difficiles à apprendre à partir de seulement 869 images d'entraînement, alors que les premières couches du ResNet-18 ont déjà appris à détecter des contours et des textures sur ImageNet.

Pour un producteur, les deux types d'erreurs n'ont pas le même coût. Une pomme de terre abîmée classée comme saine est envoyée à la vente, alors qu'une pomme de terre saine classée comme abîmée est simplement écartée. Le ResNet-18 commet moins d'erreurs du premier type (9 contre 14), mais davantage du second (19 contre 10). Selon le coût de chaque erreur, on pourrait ajuster le seuil de décision entre ces deux classes.

= Tests sur nos photographies personnelles

== Présentation des photos

Pour vérifier si nos modèles fonctionnent hors du Potatoes Dataset, nous avons pris 20 photos avec un téléphone. Elles sont très différentes des images d'entraînement : leur résolution est d'au moins 4 032 × 3 024 pixels, elles sont prises dans une cuisine sur une table sombre, avec l'éclairage de la pièce et des reflets, et nos pommes de terre sont lavées et bien plus claires que celles du tapis de tri. Les résidus végétaux sont des feuilles de salade, beaucoup plus claires que des fanes de pomme de terre. Enfin, nous n'avons pas de pierres.

Les photos sont de deux types :

- *13 photos d'un seul objet* : 10 pommes de terre et 3 feuilles de salade. Nous les avons étiquetées nous-mêmes dans un csv : 8 pommes de terre saines, 2 abîmées (zones abîmées assez visibles) et 3 plantes. Les pommes de terre qui ont seulement des germes ont été considérées comme saines car elles en ont toutes.
- *7 scènes à plusieurs objets* : Ce qu'on appelle des scènes sont les images contenant plusieurs objets, patates et feuilles de salades, à l'inverse des 13 phtos d'un seul objet. Ces scènes contiennent de 3 à une trentaine d'objets.

== Mise en forme des photos

Nos modèles ont appris à classer une image de 50 × 50 pixels centrée sur un seul objet pour ensuite les adapter et en faire des images 64 x 64 ou 128 x 128 selon le modèle. Nous avons donc fait un script python remettant nos photos dans ce format :

+ *Détection* : le plan de travail est sombre et peu saturé. Les objets sont donc repérés par un seuillage de la saturation et de la luminosité, puis séparés selon leur teinte : jaune-brun pour les pommes de terre, vert-blanc pour les feuilles. Dans les scènes, les pommes de terre qui se touchent sont séparées à l'aide des maxima de la transformée de distance.
+ *Recadrage* : chaque objet est recadré dans un carré un peu plus grand que lui, comme dans le dataset, puis réduit à 50 × 50 pixels.
+ *Classification* : l'image suit ensuite exactement le même prétraitement que les images de test.

Dans les scènes, nous ne pouvons pas dire pour chaque tubercule s'il est sain ou abîmé. Nous évaluons donc seulement si l'objet est classé dans le bon _groupe_ : pomme de terre (_Good_ ou _Damaged_), plante (_Plant_) ou pierre (_Stone_). Ce groupe vient de la couleur de l'objet lors de la détection, et nous l'avons vérifié à l'œil sur un échantillon d'images. La détection trouve 81 objets : 64 pommes de terre et 17 feuilles.

== Résultats bruts

#figure(
  image("images/perso_objets_seuls.png", width: 100%),
  caption: [images 50 × 50 obtenues à partir des 13 photos d'un seul objet, avec la classe réelle et les prédictions des deux modèles.],
) <fig-perso-seuls>

Sur les photos d'un seul objet, les résultats sont très mauvais (@tab-perso-seuls). Notre CNN ne reconnaît aucune des 13 photos : il classe 10 objets comme des pierres. Le ResNet-18 n'en reconnaît que 3 : il classe presque toutes les pommes de terre saines comme abîmées, et aucune feuille de salade comme une plante. Utiliser la photo entière, sans recadrage, ne change rien.

Sur les scènes, le ResNet-18 place 70 objets sur 81 (86 %) dans le bon groupe (@tab-perso-scenes). Ce score cache cependant le même problème : 46 des 64 pommes de terre sont classées comme abîmées, et seules 6 feuilles sur 17 sont reconnues comme des plantes. Notre CNN, lui, ne place que 26 objets sur 81 dans le bon groupe, car il classe 40 pommes de terre comme des pierres.

== Ajustement des couleurs

Les images de la @fig-perso-seuls sont nettement plus claires, plus jaunes et plus contrastées que celles du dataset (@fig-exemples). La couleur moyenne des images d'entraînement est un gris sombre, légèrement bleuté (environ 82, 82 et 74 sur 255 pour le rouge, le vert et le bleu).

Pour tester si cette différence de couleur explique les erreurs, nous avons ajouté une étape simple. Pour chaque image, et pour chaque canal de couleur, nous ramenons la moyenne et l'écart-type des pixels à ceux des images d'entraînement. Cette correction n'utilise aucune étiquette, et elle pourrait être appliquée à n'importe quelle nouvelle image.

#figure(
  image("images/perso_objets_seuls_couleurs.png", width: 100%),
  caption: [Les mêmes images après ajustement des couleurs, avec les nouvelles prédictions.],
) <fig-perso-couleurs>

#figure(
  table(
    columns: (2.2fr, 1fr, 1fr),
    align: (left, center, center),
    inset: 7pt,

    table.header([*Variante (13 photos)*], [*CNN*], [*ResNet-18*]),

    [Photo entière réduite à 50 × 50], [0 / 13], [3 / 13],
    [Objet recadré], [0 / 13], [3 / 13],
    [Objet recadré, couleurs ajustées], [0 / 13], [*12 / 13*],
  ),
  caption: [Photos d'un seul objet correctement classées (4 classes).],
) <tab-perso-seuls>

#figure(
  table(
    columns: (2.2fr, 1fr, 1fr),
    align: (left, center, center),
    inset: 7pt,

    table.header([*Variante (81 objets)*], [*CNN*], [*ResNet-18*]),

    [Couleurs d'origine], [26 (32 %)], [70 (86 %)],
    [Couleurs ajustées], [65 (80 %)], [*77 (95 %)*],
  ),
  caption: [Objets des scènes classés dans le bon groupe (pomme de terre, plante ou pierre).],
) <tab-perso-scenes>

L'effet est très important pour le ResNet-18. Il reconnaît 12 photos sur 13 : les 3 feuilles de salade, les 2 pommes de terre abîmées et 7 des 8 pommes de terre saines. Dans les scènes, il classe désormais les 17 feuilles comme des plantes, et 60 des 64 pommes de terre comme saines ou abîmées. Sur la scène de la @fig-perso-scene, il signale même comme abîmée la seule pomme de terre qui présente une zone abîmée bien visible.

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 8pt,
    image("images/perso_scene_0267_brut.png", width: 100%),
    image("images/perso_scene_0267_couleurs.png", width: 100%),
  ),
  caption: [Prédictions du ResNet-18 sur une scène, avant (à gauche) et après (à droite) l'ajustement des couleurs. La couleur de chaque cadre indique la classe prédite.],
) <fig-perso-scene>

Notre CNN profite beaucoup moins de cet ajustement. Dans les scènes, il reconnaît désormais presque toutes les pommes de terre (62 sur 64), mais seulement 3 feuilles sur 17. Sur les photos d'un seul objet, il continue de tout classer comme des pierres ou des pommes de terre abîmées. Une hypothèse est que ces photos contiennent, dans le bas du cadre, l'ombre du téléphone et un reflet blanc sur le plan de travail, qui n'existent pas dans le dataset.

== Interprétation

Ces tests montrent un décalage de domaine important : sans adaptation, aucun de nos deux modèles n'est utilisable sur des photos prises dans d'autres conditions. La couleur et la luminosité en sont la cause principale, puisqu'une simple correction des couleurs suffit à rendre le ResNet-18 presque toujours correct.

Les caractéristiques apprises sur ImageNet rendent le ResNet-18 plus robuste que notre CNN, à condition que les couleurs soient proches de celles de l'entraînement. Notre CNN, entraîné uniquement sur 869 images du tapis de tri, semble s'appuyer sur des indices propres à ce tapis, qui ne se retrouvent pas dans nos photos.

Ces résultats restent à nuancer :

- L'échantillon est très petit : 13 photos d'un seul objet, dont seulement 2 pommes de terre abîmées. Une photo représente 7.7 points d'exactitude.
- Les étiquettes ont été attribuées par nous, à l'œil. La limite entre une pomme de terre saine et une pomme de terre abîmée est souvent discutable.
- Dans les scènes, seul le groupe est évalué, et la détection n'est pas parfaite : certains cadres de feuilles contiennent aussi une pomme de terre, et quelques objets collés sont mal séparés.
- Nous avons essayé une seule correction des couleurs, choisie avant de voir ses résultats, mais nous l'avons évaluée sur ces mêmes 20 photos. Il faudrait la confirmer sur de nouvelles photos mais nous n'avions plus de pommes de terres et pas la foi d'en racheter pour faire une nouvelle poutine. D'autant plus qu'il faut en trouver des endommagées.

= Difficultés rencontrées et ajustements

== Doublons et fuite de données

La principale difficulté de ce projet a été la qualité du découpage officiel. Un modèle évalué sur les ensembles de test fournis aurait obtenu des scores qui ne mesurent pas sa capacité de généralisation, puisque la plupart des images de test sont déjà dans l'ensemble d'entraînement (@tab-fuite).

Après la déduplication, il ne reste qu'un tiers des fichiers, et les classes deviennent déséquilibrées. Nous avons dû adapter l'entraînement en conséquence : pondération des classes dans la perte, sélection du modèle sur le F1-score macro plutôt que sur l'accuracy, et augmentations de données plus fortes.

Le choix du seuil du pHash est aussi un compromis. Un seuil trop élevé regroupe des objets différents, car les images de 50 × 50 pixels se ressemblent beaucoup. Un seuil trop faible laisse passer des images du même objet dans deux ensembles différents. Nous avons retenu un seuil de 2 bits, qui ne produit aucun regroupement entre classes différentes.

== Petite taille des images

Les images de 50 × 50 pixels limitent la profondeur des réseaux. Pour notre CNN, nous les agrandissons à 64 × 64 pixels, ce qui permet d'empiler quatre blocs convolutifs. Pour le ResNet-18, nous les agrandissons à 128 × 128 pixels, afin de conserver une carte de caractéristiques exploitable à la sortie du réseau. Cet agrandissement n'ajoute pas d'information : il ne fait qu'adapter la taille de l'image à l'architecture.

== Instabilité de la validation

Avec seulement 7 pierres dans l'ensemble de validation, une seule erreur sur cette classe fait varier le F1-score macro de plusieurs points. Les courbes de validation sont donc très irrégulières (@fig-courbes-cnn), et le choix de la meilleure époque dépend en partie du hasard. Une patience élevée (10 époques) pour l'arrêt anticipé évite d'interrompre l'entraînement à cause d'une seule mauvaise époque.

= Limites des modèles

Nos modèles ont été entraînés sur des images prises par une seule caméra industrielle, sur un seul tapis de tri, avec un éclairage contrôlé. Ils restent dépendants de ces conditions :

- *Une seule face visible* : la caméra ne voit qu'une face de l'objet. Un défaut situé sur la face cachée ne peut pas être détecté.
- *Objets voisins* : un autre objet apparaît souvent sur les bords de l'image. Le modèle peut s'appuyer en partie sur cet objet plutôt que sur l'objet central.
- *Défauts de petite taille* : à 50 × 50 pixels, une petite tache ou une entaille ne couvre que quelques pixels. Ces défauts sont difficiles à distinguer d'une trace de terre.
- *Changement de conditions* : une autre caméra, un autre éclairage ou une autre variété de pomme de terre peut faire chuter les performances. Nos photos personnelles le montrent : sans ajustement des couleurs, nos deux modèles se trompent sur presque toutes les photos d'un seul objet.

Notre protocole limite aussi la portée de nos conclusions :

- Notre ensemble de test ne compte que 205 images, dont 13 pierres et 27 résidus végétaux. De faibles écarts entre deux modèles ne sont donc pas forcément significatifs.
- Les scores dépendent d'un seul découpage. Le code permet une validation croisée à 5 plis, qui donnerait une estimation plus fiable de la variabilité des résultats, mais nous ne l'avons pas exploitée dans ce rapport.
- Notre découpage ne permet plus de comparer les performances sur les pommes de terre lavées et non lavées, alors que c'était l'objectif des trois ensembles de test officiels.
- La déduplication par pHash reste approximative. Quelques images d'un même objet pourraient encore se trouver dans deux ensembles différents, ou, à l'inverse, quelques objets différents pourraient avoir été regroupés.

= Conclusion

Ce projet a comparé deux approches pour trier automatiquement les objets d'une ligne de tri de pommes de terre : un CNN entraîné à partir de zéro, et un ResNet-18 préentraîné sur ImageNet puis affiné sur nos données.

L'analyse des données a été l'étape la plus importante. Le Potatoes Dataset contient 4 145 fichiers, mais seulement 1 294 images différentes et environ 755 objets distincts. Entre 75 et 86 % des images de test officielles se trouvent déjà dans l'ensemble d'entraînement. Sans ce nettoyage, nos scores auraient été fortement surestimés. Nous avons donc refait un découpage par objet, sans fuite de données.

Sur ce découpage, notre CNN atteint 80.5 % d'exactitude et un F1-score macro de 0.741. Le ResNet-18 affiné atteint 84.9 % d'exactitude et un F1-score macro de 0.871. Le préentraînement améliore surtout la reconnaissance des classes difficiles et minoritaires : les pommes de terre abîmées et les pierres. La distinction entre pommes de terre saines et abîmées reste cependant la principale source d'erreurs pour les deux modèles.

Sur nos photos personnelles, prises dans une cuisine, les deux modèles échouent presque complètement : le ResNet-18 ne reconnaît que 3 photos d'un seul objet sur 13, et notre CNN aucune. Cet échec vient surtout de la différence de couleurs. En ramenant les couleurs de chaque image à celles du dataset, le ResNet-18 reconnaît 12 photos sur 13, et place 95 % des objets de nos scènes dans le bon groupe. Notre CNN reste en revanche peu fiable dans ces conditions. Ces résultats, obtenus sur un très petit échantillon, montrent surtout que le préentraînement rend le modèle plus robuste, mais qu'un modèle de tri doit être adapté aux conditions de prise de vue où il sera utilisé.

Pour aller plus loin, il faudrait enrichir le jeu de données avec davantage d'objets distincts, en particulier des pierres et des pommes de terre abîmées, et utiliser plusieurs vues de chaque objet pour voir toutes ses faces. Une validation croisée permettrait aussi de mesurer plus finement l'écart entre les deux modèles. Enfin, pour utiliser ces modèles dans d'autres conditions, il faudrait ajouter à l'entraînement des augmentations de couleur plus fortes, ou quelques images étiquetées prises dans les nouvelles conditions.
