# Reporting guide

- Protocol: `publication_master_v4_3_npz_unicode_leafid`; run signature `4a75ca08a64af093`; split fingerprint `d04b93f73ba3f686`.
- Primary PlantVillage benchmark: `custom_leaf_grouped_80_20`, held-out test n=10,859.
- Split selection happens before training. `auto_safe` uses the upstream predefined split only if it exactly matches local files and has zero leaf/group overlap; otherwise it falls back to the deterministic custom group-safe split.
- Upstream predefined-split audit: manifest_exact=True; crossing_leaf_groups=227.
- Validation is created only inside the selected primary development split and is leaf/group-aware. For outer CV, each inner training set must contain all 38 classes; the inner validation split maximizes class coverage and records any mathematically unavoidable missing validation classes.
- Main optimizer training set: 36,931 images (100.00% of the fixed training pool; 68.01% of all PlantVillage images).
- Report architecture results as mean ± standard deviation across fixed seeds [0, 1, 2]; the data split is fixed across seeds.
- External primary protocol: unrestricted 38-way output space (U38). Macro metrics average classes represented by the external target set; predictions may fall into any of the 38 PlantVillage classes.
- External secondary protocol: known-label-space/oracle-restricted (R). Never present R as ordinary open-set field performance.
- Use the name **Cropped-PlantDoc** for the folder-classification dataset.
- Calibration temperature is fitted on validation logits only. The selected primary test split remains untouched.
- A1 is the fixed-budget no-pretraining ablation; A10 is an extended-budget convergence diagnostic.
