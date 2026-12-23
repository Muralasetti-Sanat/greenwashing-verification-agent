"""Train the classifier on EmeraldData and save it to model/.

python scripts/train_classifier.py          train and save the final model
python scripts/train_classifier.py --cv     5-fold cross-validation as well
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from greenwashing import classifier  # noqa: E402

URL = ("https://huggingface.co/datasets/geoka/EmeraldData/"
       "resolve/main/emerald_data.csv")
SEED = 42


def cross_validate(texts, labels, weight):
    f1, auc = [], []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(folds.split(texts, labels), 1):
        tok, model = classifier.train(texts[tr], labels[tr], seed=SEED + k,
                                      positive_weight=weight)
        prob = classifier.predict(texts[te], tok, model)
        f1.append(f1_score(labels[te], prob >= 0.5))
        auc.append(roc_auc_score(labels[te], prob))
        print(f"fold {k}: F1 {f1[-1]:.3f}  ROC-AUC {auc[-1]:.3f}")
    print(f"F1 {np.mean(f1):.3f} +/- {np.std(f1, ddof=1):.3f}   "
          f"ROC-AUC {np.mean(auc):.3f} +/- {np.std(auc, ddof=1):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv", action="store_true")
    args = parser.parse_args()

    data = pd.read_csv(URL)
    texts = data["claim"].to_numpy()
    labels = (data["gold_label"] == "greenwashing").astype(int).to_numpy()
    weight = float((labels == 0).sum() / (labels == 1).sum())
    if args.cv:
        cross_validate(texts, labels, weight)

    tok, model = classifier.train(texts, labels, seed=SEED)
    tok.save_pretrained(ROOT / "model")
    model.save_pretrained(ROOT / "model")
    print(f"Model saved to {ROOT / 'model'}")
