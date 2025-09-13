Here is the link‑free, repository‑specific README populated entirely from the attached assignment, ready to paste into the repo README.md without any URLs or external references.

# DA5401 Assignment 4 — GMM‑Based Synthetic Sampling for Imbalanced Data

### Overview
This repository contains a complete, notebook‑driven workflow for handling extreme class imbalance in credit‑card fraud detection using Gaussian Mixture Model (GMM)–based synthetic sampling and rigorous evaluation against a stratified hold‑out set that preserves real‑world skew.
The pipeline includes baseline modeling, AIC/BIC‑guided GMM component selection, mixture‑aware synthetic minority generation, a compact training variant via clustering‑based undersampling, PCA visualization of learned fraud patterns, and side‑by‑side metrics comparison focused on the minority class.

### Author and course
- Name: Maj Prabhat Pandey, Roll No: DA25M002, DA5401 Assignment 4 at IIT Madras.
- Topic: GMM‑based synthetic sampling for fraud detection under extreme imbalance, with operational emphasis on improving recall while managing precision trade‑offs.

### Problem and objective
- Problem: Fraud detection on highly imbalanced data where fraudulent transactions are a tiny minority relative to normal transactions, making naïve accuracy unreliable and encouraging majority‑class bias in classifiers.
- Objective: Use GMM to learn multi‑modal minority structure and generate realistic synthetic fraud samples that improve detection performance on the original imbalanced test distribution, prioritizing recall and overall business impact.

### Dataset summary
- File used: creditcard.csv stored alongside the notebook, loaded directly from the repository root in the workflow.
- Dimensions: 284,807 rows × 31 columns with 30 numeric features plus target Class, covering Time, Amount, and PCA‑like V1–V28 projections.
- Class distribution: Normal = 284,315 (99.8273%), Fraud = 492 (0.1727%), imbalance ratio ≈ 577.9:1 indicating extreme skew and motivating synthetic minority generation.

### Data split and preprocessing
- Split: Stratified 80/20 train/test preserving class proportions, yielding train Normal = 227,451 and Fraud = 394, test Normal = 56,864 and Fraud = 98 for realistic evaluation.
- Scaling: Standardization applied via StandardScaler fit on training features and reused for test to stabilize logistic regression training across all experiments.

### Baseline model (no resampling)
- Model: LogisticRegression with max_iter = 1000 and fixed random_state trained on the imbalanced training data to quantify the starting point without any sampling.
- Test performance: Precision = 0.8267, Recall = 0.6327, F1 = 0.7168 on the original imbalanced test set, catching 62 of 98 frauds and missing 36 despite high nominal accuracy, underscoring the cost of false negatives.

### Why GMM instead of SMOTE
- Limitations of SMOTE: Linear interpolation between minority samples ignores covariance structure, assumes a single pattern, and may create unrealistic points between distant clusters in high‑dimensional spaces.
- Advantages of GMM: Learns multi‑component density with full covariance, generates samples proportional to component weights, and naturally supports multiple fraud patterns and realistic feature relationships.

### GMM model selection and fit
- Minority subset: 394 fraud cases with 30 standardized features form the input for GMM model‑selection and fitting steps.
- AIC/BIC sweep: AIC favored 13 components while BIC favored 3, with BIC chosen for parsimony and generalization, delivering large information‑criterion improvements over a single‑component baseline.
- Final GMM: GaussianMixture with 3 components converged in 8 iterations, log‑likelihood ≈ −21.85 on fraud data, component weights ≈ [0.084, 0.216, 0.701], and PCA 2D view explaining ≈ 69.8% variance, revealing three distinct fraud patterns.

### Synthetic sampling — fully balanced set
- Target: Generate 227,057 synthetic fraud samples to match 227,451 normal training samples, forming a 1:1 balanced training set with 454,902 total rows after shuffling.
- Rationale: Maximize minority coverage by training on all normal transactions plus GMM‑generated frauds sampled according to learned component weights for distribution‑aware augmentation.

### Synthetic sampling — compact “smart undersampling” set
- Method: Cluster normal training samples into 10 groups with KMeans and proportionally undersample to a compact target of 788 normals while augmenting frauds by generating 394 GMM samples to pair with 394 real frauds for 788 total.
- Result: Compact balanced dataset of 1,576 rows designed for faster training while preserving diversity in normals and multi‑modal structure in fraud via mixture‑aware sampling.
### Models trained on balanced sets
- GMM Fully Balanced: Logistic regression trained on the 454,902‑row balanced set comprising all normals and synthetic‑augmented frauds.
- GMM + Smart Undersampling: Logistic regression trained on the compact 1,576‑row balanced set comprising clustered normals and synthetic‑augmented frauds.

### Evaluation protocol
- Test distribution: Both balanced‑set models are evaluated on the untouched, imbalanced test set to reflect real‑world operating conditions and prevent overly optimistic metrics from balanced validation.
- Metrics: Reported metrics center on minority performance with Precision, Recall, and F1 for the Fraud class, supported by confusion‑matrix inspection and a comparative results table and charts.
### Results summary
| Approach | Precision | Recall | F1‑Score |  
|---|---:|---:|---:|  
| Baseline (Imbalanced) | 0.8267  | 0.6327  | 0.7168  |  
| GMM Fully Balanced | 0.0826  | 0.8980 | 0.1512  |  
| GMM + Smart Undersampling | 0.0623  | 0.8878  | 0.1164  |  

- Interpretation: Both GMM approaches deliver large recall gains to ≈ 0.89 on the original imbalanced test set, trading precision for coverage, with the fully balanced variant achieving the highest recall and the compact variant achieving comparable recall at far lower computational cost.
- Business framing: In fraud operations where missed fraud is costlier than extra reviews, these recall gains are aligned with risk priorities despite lower precision, while the compact approach improves training speed and deployability.

### Final recommendation
- Preferred pipeline: GMM + Smart Undersampling for its practical balance of high recall, smaller training footprint, and production feasibility, while retaining the mixture‑aware benefits of GMM over linear interpolation methods.
- Rationale: Comparable detection capability to the fully balanced model with significantly reduced data size and compute, supporting faster iteration and real‑time use cases without sacrificing minority coverage aims.

### Reproducibility checklist
- Place creditcard.csv in the repository root so the notebook loads the file as used in the analysis, ensuring consistent data access paths for all steps of the workflow.
- Execute cells to perform stratified split, scaling, baseline modeling, GMM selection and fitting, synthetic sampling, compact undersampling, model training on both balanced sets, and evaluation on the original test set with plots and reports.

### Key figures and diagnostics
- Imbalance ratio: ≈ 577.9:1 with Fraud at 0.1727% of all transactions, validating the need for specialized sampling beyond accuracy‑driven baselines.
- GMM diagnostics: BIC‑selected 3 components with weights ≈ [0.084, 0.216, 0.701], PCA variance ≈ 69.8%, and pattern counts of 33 (8.4%), 85 (21.6%), and 276 (70.1%), highlighting distinct fraud modes.

### Dependencies used in the notebook
- Core stack: pandas, numpy, matplotlib, seaborn, scikit‑learn (LogisticRegression, GaussianMixture, KMeans, StandardScaler, PCA), and warnings configuration for clean outputs as reflected in the imports and workflow.
- Randomness control: NumPy random seed set to 42 and model random_state fixed to ensure reproducible splits, training, and sampling outcomes across runs.[1]

[1](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/41929489/978f8cbd-eeb8-440a-9dc2-aabc66d7ff28/assignment_4.pdf)
