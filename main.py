import subprocess
import sys

STEPS = [
    ("generate_synthetic_data.py", "Generating synthetic genome dataset"),
    ("leakage_check.py", "Running clonal leakage check"),
    ("train_models.py", "Training models with cluster-aware CV"),
    ("naive_vs_cluster_cv_comparison.py", "Comparing naive vs. cluster-aware CV"),
    ("shap_analysis.py", "Running SHAP interpretability analysis"),
]

def main():
    for script, description in STEPS:
        print(f"\n{'='*60}\n{description}\n{'='*60}")
        result = subprocess.run([sys.executable, script])
        if result.returncode != 0:
            print(f"Step failed: {script}")
            sys.exit(1)
    print("\nPipeline complete. See /results for all outputs.")

if __name__ == "__main__":
    main()
