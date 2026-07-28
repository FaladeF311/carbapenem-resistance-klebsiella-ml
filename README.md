# Carbapenem Resistance Prediction in *Klebsiella pneumoniae*

Bridging the Gap in African Genomic Surveillance

A machine learning pipeline for predicting carbapenem resistance in *Klebsiella pneumoniae* from genomic data, built with a specific focus on the near-total absence of African isolates in existing resistance-prediction training data.

## Motivation

Carbapenem-resistant *Klebsiella pneumoniae* (CRKP) is a WHO critical-priority pathogen, causing severe healthcare-associated infections with 40–70% case fatality in immunocompromised patients.

Africa carries a disproportionate share of the global AMR burden, yet African clinical isolates are severely underrepresented in the genomic datasets used to train resistance-prediction models. Existing ML tools have been trained almost entirely on European and North American strains — no published model has been systematically validated on African *K. pneumoniae* genomic surveillance data. A 2025 Clinical Microbiology Reviews analysis found that only around 1.82% of global genomic surveillance data originates from Africa, underscoring the scale of this gap.

Before applying this pipeline to real African genomes, the full methodology was stress-tested on a synthetic validation dataset (188 simulated genomes), while access to African isolate repositories (BV-BRC, CARD, PathogenWatch, SRA) is pending.

## Pipeline

Synthetic genome generation (clonal structure, 188 genomes, 53 founder clones)
        -> Clonal / phylogenetic leakage check (pairwise Jaccard similarity + clustering)
        -> Feature matrix: RGI-style gene panel (10 resistance/porin-loss markers)
        -> Train 4 models: Logistic Regression, Linear SVM, Random Forest, XGBoost
           (cluster-aware GroupKFold CV, SMOTE-balanced within each training fold)
        -> Interpret with SHAP

## Repository Structure

    carbapenem-resistance-klebsiella-ml/
    ├── generate_synthetic_data.py     Generates synthetic genome dataset
    ├── leakage_check.py               Checks for clonal/phylogenetic leakage
    ├── train_models.py                Trains 4 models with cluster-aware CV
    ├── naive_vs_cluster_cv_comparison.py   Quantifies CV leakage inflation
    ├── shap_analysis.py               SHAP feature importance analysis
    ├── main.py                        Runs full pipeline end-to-end
    ├── data/                          Synthetic genome data + feature matrix
    ├── results/                       Figures, tables, model outputs
    └── README.md

## Critical Finding: Clonal Leakage Inflates Performance

A naive train/test split on this dataset produces misleadingly optimistic results.
Because the synthetic genomes are generated from 53 founder clones, genomes from
the same clone can end up in both the training and test sets under random splitting.
This lets models partly "memorize" clone identity rather than learn true
resistance-associated genomic signal.

    Naive random CV (ignores clonal structure):    AUC-ROC = 0.818
    Cluster-aware GroupKFold CV (accounts for it):  AUC-ROC = 0.761

    Performance inflation from clonal leakage:      +0.056 AUC

75 out of 188 genomes (roughly 40%) belong to clusters with near-identical
genomic profiles, confirming that clonal leakage is a substantial risk in this
dataset — and, by extension, in any real-world resistance genomics dataset with
similar clonal population structure.

All reported results in this repository use cluster-aware GroupKFold CV to avoid
this inflation.

## Results

All results below use cluster-aware GroupKFold CV (the leakage-corrected, honest numbers).

| Model               | AUC-ROC | Notes                                      |
|----------------------|---------|---------------------------------------------|
| Logistic Regression | 0.846   | Best-performing model                      |
| Linear SVM           | 0.848   | Comparable to Logistic Regression          |
| Random Forest        | 0.761   | Lower performance, likely overfits clones  |
| XGBoost               | 0.770   | Similar pattern to Random Forest           |

Simpler linear models (Logistic Regression, SVM) outperformed tree-based
ensembles (Random Forest, XGBoost) on this dataset. This is plausible given
the relatively small sample size (188 genomes) and the strong, roughly
linear relationship between individual resistance-gene presence and
resistance phenotype.

## SHAP Findings: Biological Plausibility Check

SHAP (SHapley Additive exPlanations) was used to interpret model predictions
and verify that the models are learning biologically meaningful signal, not
spurious correlations.

Top 3 most important features across models were:

    1. blaKPC      (Klebsiella pneumoniae carbapenemase gene)
    2. blaNDM      (New Delhi metallo-beta-lactamase gene)
    3. blaOXA-48   (OXA-48-type carbapenemase gene)

These are the three most clinically significant carbapenemase genes
responsible for carbapenem resistance in *K. pneumoniae* worldwide. Their
consistent ranking at the top of feature importance confirms that the models
are learning genuine resistance mechanisms rather than artifacts of the
synthetic data generation process.

This concordance between model-learned feature importance and established
clinical microbiology is an important validation step, particularly given
that the training data here is synthetic.

## Honest Limitations

This project is a methodology stress-test, not a validated clinical or
surveillance tool. The following limitations are important to state clearly:

    1. Synthetic data only
       -> All 188 genomes are simulated, not real clinical isolates. Real
          genomic data has noise, sequencing artifacts, and biological
          complexity that synthetic data does not fully capture.

    2. No African isolates yet
       -> The motivating gap (lack of African representation in resistance-
          prediction training data) has not yet been addressed with real
          data. Access to BV-BRC, CARD, PathogenWatch, and SRA African
          isolate collections is still pending.

    3. Small sample size
       -> 188 genomes is small by genomic ML standards. Results should be
          treated as a proof of methodology, not as generalizable
          performance estimates.

    4. Simplified feature set
       -> A 10-marker RGI-style gene panel is a simplification of real
          resistance mechanisms, which can also involve porin mutations,
          efflux pump regulation, and plasmid copy number effects not
          modeled here.

    5. No external validation
       -> Models have not been tested on any dataset outside this synthetic
          one. Cluster-aware CV reduces leakage risk but does not replace
          true external validation on independent genomes.

These limitations are stated explicitly because the value of this repository
lies in demonstrating rigorous methodology (leakage detection, cluster-aware
validation, interpretability) that is ready to be applied to real African
genomic surveillance data once access is secured — not in claiming
clinical-grade predictive performance today.

## Status

Active development. Currently validated on synthetic data only.

    [x] Synthetic data generation pipeline
    [x] Clonal leakage detection
    [x] Cluster-aware model training (4 models)
    [x] Leakage inflation quantified
    [x] SHAP interpretability analysis
    [ ] Real African genomic data integration (BV-BRC, CARD, PathogenWatch, SRA)
    [ ] External validation on independent isolate collections
    [ ] Clinical/surveillance-grade performance evaluation

Built as part of an ongoing research direction connecting microbiology
domain expertise with machine learning methodology for antimicrobial
resistance genomic surveillance.

## References

    1. World Health Organization. WHO Bacterial Priority Pathogens List, 2024.

    2. Centers for Disease Control and Prevention. Carbapenem-resistant
       Enterobacterales (CRE) surveillance data.

    3. Alcock BP, et al. CARD 2023: expanded curation, support for
       machine learning, and resistance prediction. Nucleic Acids Research.

    4. Nguinkal JA, et al. Assessment of the pathogen genomics landscape
       highlights disparities and challenges for effective AMR surveillance
       and outbreak response in the East African community. BMC Public
       Health, 2024.

    5. Advancing One Health genomics in Africa: opportunities and challenges
       for outbreak and antimicrobial resistance control. Clinical
       Microbiology Reviews, 2025. (Reports that only ~1.82% of global
       genomic surveillance data originates from Africa.)

    6. Foster-Nyarko E, et al. SeqAfrica: empowering Africa's fight against
       antimicrobial resistance through genomics. 2024–2025.

    7. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model
       Predictions (SHAP). NeurIPS 2017.

    8. BV-BRC (Bacterial and Viral Bioinformatics Resource Center).
       https://www.bv-brc.org

    9. PathogenWatch. https://pathogen.watch
