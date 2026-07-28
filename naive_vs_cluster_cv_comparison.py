import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE

GENES = [
    "blaKPC", "blaNDM", "blaOXA_48", "ompK36_loss", "fosA",
    "aac6_Ib", "qnrB", "blaTEM", "acrAB_upreg", "mgrB_mut",
]
RANDOM_STATE = 42


def evaluate(X, y, groups, cv_type):
    scores = []
    if cv_type == "naive":
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        splits = cv.split(X, y)
    else:
        cv = GroupKFold(n_splits=5)
        splits = cv.split(X, y, groups)

    for train_idx, test_idx in splits:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if min(np.bincount(y_train)) >= 2:
            sm = SMOTE(random_state=RANDOM_STATE)
            X_train, y_train = sm.fit_resample(X_train, y_train)

        model = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        if len(np.unique(y_test)) > 1:
            scores.append(roc_auc_score(y_test, y_prob))
    return np.mean(scores)


def main():
    df = pd.read_csv("data/genomes_with_leakage_clusters.csv")
    X = df[GENES].values
    y = df["resistant"].values
    groups = df["leakage_cluster"].values

    naive_auc = evaluate(X, y, groups, "naive")
    cluster_auc = evaluate(X, y, groups, "cluster_aware")

    print(f"Naive random 5-fold CV AUC-ROC:      {naive_auc:.3f}")
    print(f"Cluster-aware GroupKFold CV AUC-ROC: {cluster_auc:.3f}")
    print(f"Inflation from ignoring clonal leakage: {naive_auc - cluster_auc:+.3f}")

    pd.DataFrame({
        "CV method": ["Naive random 5-fold", "Cluster-aware GroupKFold"],
        "AUC-ROC": [round(naive_auc, 3), round(cluster_auc, 3)],
    }).to_csv("results/naive_vs_cluster_cv.csv", index=False)


if __name__ == "__main__":
    main()
