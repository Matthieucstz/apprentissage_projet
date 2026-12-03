"""Chaîne complète : traitement des données, puis entraînement et évaluation du petit CNN.

    python main.py

Le modèle est évalué sur val après son entraînement. Pour le test : python evaluate.py --split test
"""
import donnees
from donnees import Config
from entrainement_smallCNN import SmallCNN, train_and_save
from evaluate import evaluate

def main():
    cfg = Config()

    print("\n========== 1. Traitement des données ==========")
    donnees.run(cfg)

    print("\n========== 2. Entraînement ==========")
    train_and_save(cfg)

    print("\n========== 3. Évaluation ==========")
    evaluate(SmallCNN(), cfg, "val")


if __name__ == "__main__":
    main()
