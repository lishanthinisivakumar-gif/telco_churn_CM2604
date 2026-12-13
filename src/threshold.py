"""Choose a better decision threshold for the selected model."""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from data import OUT, SEED
from train import split


def scores(y, prob, threshold):
    pred = prob >= threshold
    return {"threshold": threshold,
            "precision": precision_score(y, pred),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred)}


def main():
    X_train, X_test, y_train, y_test = split()
    model = joblib.load(OUT / "models.joblib")[("RandomForest", "tuned")]

    # Pick the threshold using training data only, so the test set stays unseen
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_prob = cross_val_predict(clone(model), X_train, y_train, cv=cv,
                                   method="predict_proba")[:, 1]
    options = [scores(y_train, train_prob, t / 100) for t in range(10, 91)]
    best = max(options, key=lambda row: row["f1"])["threshold"]

    test_prob = model.predict_proba(X_test)[:, 1]
    results = pd.DataFrame([scores(y_test, test_prob, t) for t in (0.5, best)])
    results.to_csv(OUT / "threshold_results.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()