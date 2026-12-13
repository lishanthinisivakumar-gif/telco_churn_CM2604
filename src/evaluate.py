"""Test-set comparison, fairness check and feature importance."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score,
                             average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from data import OUT, SEED
from train import split


def main():
    _, X_test, _, y_test = split()
    models = joblib.load(OUT / "models.joblib")

    rows = []
    for (name, setting), model in models.items():
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        rows.append({"model": name, "setting": setting,
                     "accuracy": accuracy_score(y_test, pred),
                     "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred),
                     "f1": f1_score(y_test, pred),
                     "roc_auc": roc_auc_score(y_test, prob),
                     "pr_auc": average_precision_score(y_test, prob)})
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "test_results.csv", index=False)
    print(results.round(3).to_string(index=False))

    tuned = {n: m for (n, s), m in models.items() if s == "tuned"}
    for display, fname in [(RocCurveDisplay, "roc"), (PrecisionRecallDisplay, "pr")]:
        ax = plt.subplots()[1]
        for name, model in tuned.items():
            display.from_estimator(model, X_test, y_test, ax=ax, name=name)
        plt.savefig(OUT / f"{fname}_curves.png", dpi=150)
        plt.close()

    for name, model in tuned.items():
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
        plt.title(name)
        plt.savefig(OUT / f"confusion_{name}.png", dpi=150)
        plt.close()

    # Choose the model on cross-validation scores, never on the test set
    cv = pd.read_csv(OUT / "cv_results.csv").query("setting == 'tuned'")
    best_name = cv.loc[cv["average_precision"].idxmax(), "model"]
    best = tuned[best_name]
    print("\nSelected model:", best_name)

    pred = pd.Series(best.predict(X_test), index=X_test.index)
    fairness = []
    for col in ["gender", "SeniorCitizen"]:
        for group, idx in X_test.groupby(col).groups.items():
            yt, yp = y_test.loc[idx], pred.loc[idx]
            fairness.append({"attribute": col, "group": group, "n": len(idx),
                             "recall": recall_score(yt, yp),
                             "false_positive_rate": yp[yt == 0].mean(),
                             "predicted_churn_rate": yp.mean()})
    fairness = pd.DataFrame(fairness)
    fairness.to_csv(OUT / "fairness.csv", index=False)
    print(fairness.round(3).to_string(index=False))

    imp = permutation_importance(best, X_test, y_test, n_repeats=10,
                                 scoring="average_precision", random_state=SEED)
    pd.Series(imp.importances_mean, index=X_test.columns).nlargest(10)[::-1].plot.barh()
    plt.title(f"Permutation importance ({best_name})")
    plt.tight_layout()
    plt.savefig(OUT / "importance.png", dpi=150)


if __name__ == "__main__":
    main()
