"""Baseline and tuned versions of the three models."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from data import OUT, SEED, get_xy
from preprocess import make_preprocessor

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

# name: (estimator, needs scaling, hyperparameter grid)
MODELS = {
    "KNN": (KNeighborsClassifier(), True, {
        "model__n_neighbors": [5, 11, 21, 31, 51, 71],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2]}),
    "LogisticRegression": (LogisticRegression(max_iter=5000), True, {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"]}),
    "RandomForest": (RandomForestClassifier(random_state=SEED), False, {
        "model__n_estimators": [200, 400],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [1, 5, 10],
        "model__class_weight": [None, "balanced"]}),
}


def split():
    X, y = get_xy()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def main():
    OUT.mkdir(exist_ok=True)
    X_train, _, y_train, _ = split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}

    for name, (estimator, scale, grid) in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor(scale)), ("model", estimator)])

        base = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        rows.append({"model": name, "setting": "baseline",
                     **{m: base[f"test_{m}"].mean() for m in SCORING}})
        fitted[(name, "baseline")] = pipe.fit(X_train, y_train)

        search = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING,
                              refit="average_precision", n_jobs=-1)
        search.fit(X_train, y_train)
        i = search.best_index_
        rows.append({"model": name, "setting": "tuned",
                     **{m: search.cv_results_[f"mean_test_{m}"][i] for m in SCORING}})
        fitted[(name, "tuned")] = search.best_estimator_
        print(name, "best parameters:", search.best_params_)

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "cv_results.csv", index=False)
    print(results.round(3).to_string(index=False))
    joblib.dump(fitted, OUT / "models.joblib")


if __name__ == "__main__":
    main()
