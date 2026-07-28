import numpy as np
import pandas as pd

RNG_SEED = 42
N_GENOMES = 188
N_CLUSTERS = 53

GENES = [
    "blaKPC", "blaNDM", "blaOXA_48", "ompK36_loss", "fosA",
    "aac6_Ib", "qnrB", "blaTEM", "acrAB_upreg", "mgrB_mut",
]

GENE_WEIGHTS = {
    "blaKPC": 4.5, "blaNDM": 4.2, "blaOXA_48": 3.4, "ompK36_loss": 2.0,
    "fosA": 0.5, "aac6_Ib": 0.4, "qnrB": 0.3, "blaTEM": 0.6,
    "acrAB_upreg": 0.7, "mgrB_mut": 0.6,
}

def make_clonal_base_profiles(n_clusters, genes, rng):
    base_profiles = []
    for _ in range(n_clusters):
        profile = {}
        carries_carbapenemase = rng.random() < 0.45
        if carries_carbapenemase:
            carbapenemase = rng.choice(["blaKPC", "blaNDM", "blaOXA_48"])
            profile[carbapenemase] = 1
            profile["ompK36_loss"] = int(rng.random() < 0.6)
        for gene in genes:
            if gene not in profile:
                profile[gene] = int(rng.random() < 0.25)
        base_profiles.append(profile)
    return base_profiles

def expand_clusters_to_genomes(base_profiles, n_genomes, genes, rng):
    n_clusters = len(base_profiles)
    assignments = list(range(n_clusters))
    remaining = n_genomes - n_clusters
    cluster_weights = rng.dirichlet(np.ones(n_clusters) * 0.8)
    assignments += list(rng.choice(n_clusters, size=remaining, p=cluster_weights))
    cluster_assignments = rng.permutation(assignments)

    records = []
    for genome_idx in range(n_genomes):
        cluster_id = cluster_assignments[genome_idx]
        base = base_profiles[cluster_id].copy()
        for gene in genes:
            if rng.random() < 0.03:
                base[gene] = 1 - base[gene]
        base["cluster_id"] = cluster_id
        base["genome_id"] = f"SIM_{genome_idx:04d}"
        records.append(base)
    return pd.DataFrame(records)

def assign_resistance_labels(df, genes, weights, rng):
    logits = np.zeros(len(df))
    for gene in genes:
        logits += df[gene].values * weights[gene]
    logits = logits - np.mean(logits) + rng.normal(0, 0.6, size=len(df))
    probs = 1 / (1 + np.exp(-logits))
    labels = (rng.random(len(df)) < probs).astype(int)
    df["resistant"] = labels
    return df

def main():
    rng = np.random.default_rng(RNG_SEED)
    base_profiles = make_clonal_base_profiles(N_CLUSTERS, GENES, rng)
    df = expand_clusters_to_genomes(base_profiles, N_GENOMES, GENES, rng)
    df = assign_resistance_labels(df, GENES, GENE_WEIGHTS, rng)
    cols = ["genome_id", "cluster_id"] + GENES + ["resistant"]
    df = df[cols]
    df.to_csv("data/synthetic_genomes.csv", index=False)
    print(f"Saved {len(df)} genomes. Resistance prevalence: {df['resistant'].mean():.2%}")
    print(f"Clusters: {df['cluster_id'].nunique()}")

if __name__ == "__main__":
    main()
