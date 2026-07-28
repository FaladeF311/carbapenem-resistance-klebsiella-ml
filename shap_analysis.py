import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

GENES = [
    "blaKPC", "blaNDM", "blaOXA_48", "ompK36_loss", "fosA",
    "aac6_Ib", "qnrB", "blaTEM", "acrAB_upreg", "mgrB_mut",
]
RANDOM_STATE = 42

def main():
    df = pd.read_csv("data/genomes_with_leakage_clusters.csv")
    X = df[GENES]
    y = df["resistant"]

    model = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    mean_abs_shap = np.abs(sv).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=GENES).sort_values(ascending=False)
    print(importance)

    importance_sorted = importance.sort_values(ascending=True)
    colors = ["#B8860B" if i == len(importance_sorted) - 1 else "#2E7D6E" for i in range(len(importance_sorted))]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importance_sorted.index, importance_sorted.values, color=colors)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top Predictive Features — Random Forest\n(simulated validation set)")
    plt.tight_layout()
    plt.savefig("results/fig3_shap_feature_importance.png", dpi=150)
    plt.close()

    importance.to_csv("results/shap_feature_importance.csv")
    print("Saved SHAP plot and table")

if __name__ == "__main__":
    main()
