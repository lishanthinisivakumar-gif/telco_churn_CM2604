"""Does removing gender and senior citizen status make the model fairer?"""
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import recall_score

from data import OUT
from train import split


def main():
    X_train, X_test, y_train, y_test = split()
    model = joblib.load(OUT / "models.joblib")[("RandomForest", "tuned")]

    rows = []
    for label, drop in [("all features", []),
                        ("without sensitive", ["gender", "SeniorCitizen"])]:
        fitted = clone(model).fit(X_train.drop(columns=drop), y_train)
        pred = pd.Series(fitted.predict(X_test.drop(columns=drop)),
                         index=X_test.index)
        for group, idx in X_test.groupby("SeniorCitizen").groups.items():
            yt, yp = y_test.loc[idx], pred.loc[idx]
            rows.append({"model": label, "senior": group,
                         "recall": recall_score(yt, yp),
                         "false_positive_rate": yp[yt == 0].mean()})

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "fairness_experiment.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()