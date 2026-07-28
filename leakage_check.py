import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster

GENES = [
    "blaKPC", "blaNDM", "blaOXA_48", "ompK36_loss", "fosA",
    "aac6_Ib", "qnrB", "blaTEM", "acrAB_upreg", "mgrB_mut",
]
SIMILARITY_THRESHOLD = 0.95

def compute_jaccard_similarity(gene_matrix):
    dist = pdist(gene_matrix, metric="jaccard")
    return 1 - squareform(dist)

def assign_leakage_clusters(sim_matrix, threshold=SIMILARITY_THRESHOLD):
    dist_matrix = 1 - sim_matrix
    np.fill_diagonal(dist_matrix, 0)
    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method="average")
    return fcluster(Z, t=1 - threshold, criterion="distance")

def plot_similarity_heatmap(sim_matrix, n_show, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim_matrix[:n_show, :n_show], cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_title(f"Pairwise Gene-Profile Similarity\n(first {n_show} simulated genomes)")
    ax.set_xlabel("Genome index")
    ax.set_ylabel("Genome index")
    plt.colorbar(im, ax=ax, label="Jaccard similarity")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved heatmap to {out_path}")

def main():
    df = pd.read_csv("data/synthetic_genomes.csv")
    gene_matrix = df[GENES].values
    sim_matrix = compute_jaccard_similarity(gene_matrix)
    leakage_clusters = assign_leakage_clusters(sim_matrix, SIMILARITY_THRESHOLD)
    df["leakage_cluster"] = leakage_clusters

    print(f"Genomes: {len(df)}")
    print(f"Detected clonal clusters at {SIMILARITY_THRESHOLD} similarity threshold: {df['leakage_cluster'].nunique()}")

    df.to_csv("data/genomes_with_leakage_clusters.csv", index=False)
    plot_similarity_heatmap(sim_matrix, n_show=120, out_path="results/fig2_pairwise_similarity.png")

if __name__ == "__main__":
    main()
