# Summary (QUICK smoke test)
GPU: NVIDIA GeForce RTX 5070 | AMP BF16 | torch 2.13.0+cu132
Protocol: publication_master_v4_3_npz_unicode_leafid | signature=85791f6356ba1552 | resize=center_crop | deterministic=True
Split fingerprint: 23b382386f7cb7f5
Upstream official train/test: 43596/10709
Primary split: custom_leaf_grouped_80_20 | dev/test=43446/219
Official split audit: manifest_exact=True, crossing_groups=227
Training pool/main-train/val/test: 36931/614/191/219
Main optimizer subset: 1.66% of training pool; 1.13% of full dataset

[CMP] mobilenetv3_large_100: test_f1 14.64±0.00, Cropped-PD unrestricted-F1 5.08±0.00, Cropped-PD restricted-F1 4.86±0.00, PP2020 unrestricted-F1 5.13±0.00, PP2020 restricted-F1 32.82±0.00
[CMP] resnet18: test_f1 2.28±0.00, Cropped-PD unrestricted-F1 0.47±0.00, Cropped-PD restricted-F1 4.10±0.00, PP2020 unrestricted-F1 9.89±0.00, PP2020 restricted-F1 24.76±0.00
[ABL] A0: pv_color_f1 2.28±0.00, Cropped-PD unrestricted-F1 0.47±0.00, Cropped-PD restricted-F1 4.10±0.00, PP2020 unrestricted-F1 9.89±0.00, PP2020 restricted-F1 24.76±0.00
[ABL] A1: pv_color_f1 3.86±0.00, Cropped-PD unrestricted-F1 0.73±0.00, Cropped-PD restricted-F1 0.86±0.00, PP2020 unrestricted-F1 0.00±0.00, PP2020 restricted-F1 22.15±0.00
[ABL] A7: pv_color_f1 1.53±0.00, Cropped-PD unrestricted-F1 1.37±0.00, Cropped-PD restricted-F1 2.40±0.00, PP2020 unrestricted-F1 4.44±0.00, PP2020 restricted-F1 17.96±0.00
[CV] resnet18: outer_test_f1 1.19±0.31
[DS] resnet18 20% of train pool: test_f1 2.90±0.00

Result records: 8
Reused records: 0
Distinct training executions represented: 8
Pretrained weights: mobilenetv3_large_100.ra_in1k, resnet18.a1_in1k