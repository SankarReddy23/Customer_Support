"""Compare classifiers on matched folds and tune the strongest challenger."""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .baseline import evaluate, partition, pipeline, tickets
from .common import CFG


def compare(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    """Select on training CV and evaluate the chosen model on untouched rows."""
    seed = CFG["seed"]
    candidates = {
        "Naive Bayes": pipeline(),
        "Logistic Regression": pipeline(LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=seed)),
        "Random Forest": pipeline(RandomForestClassifier(
            n_estimators=CFG["trees"], class_weight="balanced", random_state=seed)),
        "Gradient Boosting": pipeline(GradientBoostingClassifier(
            n_estimators=CFG["boost_stages"], max_depth=2, max_features="sqrt",
            random_state=seed))}
    folds = StratifiedKFold(CFG["folds"], shuffle=True, random_state=seed)
    x, y = train.text, train["product"]
    scores = {}
    for name, estimator in candidates.items():
        values = cross_val_score(estimator, x, y, cv=folds, scoring="f1_macro",
                                 error_score="raise")
        scores[name] = {"mean": float(values.mean()), "std": float(values.std())}
        print(name, scores[name], flush=True)
    best = max(list(candidates)[1:], key=lambda name: scores[name]["mean"])
    params = {"Logistic Regression": "C", "Random Forest": "min_samples_leaf",
              "Gradient Boosting": "max_depth"}
    values = CFG["grid"] if best == "Logistic Regression" else [1, 2, 3]
    search = GridSearchCV(candidates[best], {"model__" + params[best]: values},
                          cv=folds, scoring="f1_macro", error_score="raise")
    search.fit(x, y)
    baseline = candidates["Naive Bayes"].fit(x, y)
    accepted = search.best_score_ >= scores["Naive Bayes"]["mean"] + CFG["margin"]
    chosen = search.best_estimator_ if accepted else baseline
    return chosen, {"cv": scores, "challenger": best, "params": search.best_params_,
                    "tuned_cv": search.best_score_, "selected": best if accepted else "Naive Bayes",
                    "baseline": evaluate(baseline, test), "final": evaluate(chosen, test)}


if __name__ == "__main__":
    from .artifacts import publish

    train, test = partition(tickets())
    model, report = compare(train, test)
    publish(model, report, train, test)
