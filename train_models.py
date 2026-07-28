import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, matthews_corrcoef
from imblearn.over_sampling import SMOTE

GENES = [
    "blaKPC", "blaNDM", "blaOXA_48", "ompK36_loss", "fosA",
    "aac6_Ib", "qnrB", "blaTEM", "acrAB_upreg", "mgrB_mut",
]
RANDOM_STATE = 42
N_SPLITS = 5

def cluster_aware_cv_evaluate(X, y, groups, model_builder, n_splits=N_SPLITS):
    gkf = GroupKFold(n_splits=n_splits)
    metrics = {"AUC-ROC": [], "Recall": [], "Precision": [], "F1": [], "MCC": []}

    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if len(np.unique(y_train)) > 1 and min(np.bincount(y_train)) >= 2:
            sm = SMOTE(random_state=RANDOM_STATE)
            X_train, y_train = sm.fit_resample(X_train, y_train)

        model = model_builder()
        model.fit(X_train, y_train)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
        else:
            y_prob = model.decision_function(X_test)
            y_pred = model.predict(X_test)

        if len(np.unique(y_test)) > 1:
            metrics["AUC-ROC"].append(roc_auc_score(y_test, y_prob))
        metrics["Recall"].append(recall_score(y_test, y_pred, zero_division=0))
        metrics["Precision"].append(precision_score(y_test, y_pred, zero_division=0))
        metrics["F1"].append(f1_score(y_test, y_pred, zero_division=0))
        metrics["MCC"].append(matthews_corrcoef(y_test, y_pred))

    return {k: np.mean(v) for k, v in metrics.items()}

def main():
    df = pd.read_csv("data/genomes_with_leakage_clusters.csv")
    X = df[GENES].values
    y = df["resistant"].values
    groups = df["leakage_cluster"].values

    model_builders = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Linear SVM": lambda: CalibratedClassifierCV(LinearSVC(random_state=RANDOM_STATE, max_iter=5000), cv=3),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            eval_metric="logloss", random_state=RANDOM_STATE,
        ),
    }

    results = {}
    for name, builder in model_builders.items():
        print(f"Evaluating {name}...")
        results[name] = cluster_aware_cv_evaluate(X, y, groups, builder)

    results_df = pd.DataFrame(results).T
    results_df = results_df[["AUC-ROC", "Recall", "Precision", "F1", "MCC"]].round(3)
    print("\nCluster-aware CV results (leakage-corrected):")
    print(results_df)

    results_df.to_csv("results/model_comparison_results.csv")
    print("Saved results table")

if __name__ == "__main__":
    main()
