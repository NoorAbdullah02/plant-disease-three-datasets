# Summary (full audited run)
GPU: NVIDIA GeForce RTX 5070 | AMP BF16 | torch 2.13.0+cu132
Protocol: publication_master_v4_3_npz_unicode_leafid | signature=4a75ca08a64af093 | resize=center_crop | deterministic=True
Split fingerprint: d04b93f73ba3f686
Upstream official train/test: 43596/10709
Primary split: custom_leaf_grouped_80_20 | dev/test=43446/10859
Official split audit: manifest_exact=True, crossing_groups=227
Training pool/main-train/val/test: 36931/36931/6515/10859
Main optimizer subset: 100.00% of training pool; 68.01% of full dataset

[CMP] convnext_tiny: test_f1 99.30±0.33, Cropped-PD unrestricted-F1 22.91±2.31, Cropped-PD restricted-F1 25.46±2.42, PP2020 unrestricted-F1 44.19±2.49, PP2020 restricted-F1 64.18±11.09
[CMP] efficientnet_b0: test_f1 99.43±0.06, Cropped-PD unrestricted-F1 15.00±1.71, Cropped-PD restricted-F1 15.95±1.51, PP2020 unrestricted-F1 12.94±9.26, PP2020 restricted-F1 61.67±9.50
[CMP] mobilenetv3_large_100: test_f1 99.29±0.23, Cropped-PD unrestricted-F1 14.90±0.80, Cropped-PD restricted-F1 17.14±1.04, PP2020 unrestricted-F1 21.79±1.80, PP2020 restricted-F1 60.58±14.95
[CMP] resnet18: test_f1 99.04±0.05, Cropped-PD unrestricted-F1 19.21±1.01, Cropped-PD restricted-F1 20.87±1.40, PP2020 unrestricted-F1 35.61±2.47, PP2020 restricted-F1 61.84±3.78
[CMP] resnet50: test_f1 99.35±0.10, Cropped-PD unrestricted-F1 24.29±1.75, Cropped-PD restricted-F1 25.33±1.49, PP2020 unrestricted-F1 37.46±12.43, PP2020 restricted-F1 54.67±7.03
[CMP] vit_small_patch16_224: test_f1 99.55±0.04, Cropped-PD unrestricted-F1 24.03±0.64, Cropped-PD restricted-F1 25.56±0.51, PP2020 unrestricted-F1 47.00±5.45, PP2020 restricted-F1 60.43±4.92
[ABL] A0: pv_color_f1 99.04±0.05, Cropped-PD unrestricted-F1 19.21±1.01, Cropped-PD restricted-F1 20.87±1.40, PP2020 unrestricted-F1 35.61±2.47, PP2020 restricted-F1 61.84±3.78
[ABL] A1: pv_color_f1 97.65±0.41, Cropped-PD unrestricted-F1 7.81±0.56, Cropped-PD restricted-F1 8.93±0.60, PP2020 unrestricted-F1 4.26±0.59, PP2020 restricted-F1 30.26±2.50
[ABL] A10: pv_color_f1 98.63±0.11, Cropped-PD unrestricted-F1 8.27±0.52, Cropped-PD restricted-F1 8.93±0.99, PP2020 unrestricted-F1 5.25±2.06, PP2020 restricted-F1 35.19±5.02
[ABL] A2: pv_color_f1 92.71±0.13, Cropped-PD unrestricted-F1 16.11±0.09, Cropped-PD restricted-F1 17.29±0.18, PP2020 unrestricted-F1 13.61±0.23, PP2020 restricted-F1 17.24±0.07
[ABL] A3: pv_color_f1 98.74±0.05, Cropped-PD unrestricted-F1 18.43±1.16, Cropped-PD restricted-F1 19.81±0.66, PP2020 unrestricted-F1 37.28±7.62, PP2020 restricted-F1 60.36±7.22
[ABL] A4: pv_color_f1 99.06±0.23, Cropped-PD unrestricted-F1 17.38±0.46, Cropped-PD restricted-F1 18.60±0.25, PP2020 unrestricted-F1 27.30±4.48, PP2020 restricted-F1 58.44±8.07
[ABL] A5: pv_color_f1 98.95±0.35, Cropped-PD unrestricted-F1 17.51±1.78, Cropped-PD restricted-F1 19.06±1.59, PP2020 unrestricted-F1 37.99±2.90, PP2020 restricted-F1 59.57±1.50
[ABL] A6: pv_color_f1 98.82±0.08, Cropped-PD unrestricted-F1 21.46±0.95, Cropped-PD restricted-F1 22.61±0.95, PP2020 unrestricted-F1 33.40±3.09, PP2020 restricted-F1 69.64±4.53
[ABL] A7: pv_color_f1 87.25±3.51, Cropped-PD unrestricted-F1 19.83±1.18, Cropped-PD restricted-F1 21.41±1.40, PP2020 unrestricted-F1 29.06±5.60, PP2020 restricted-F1 62.40±2.45
[ABL] A8: pv_color_f1 98.57±0.12, Cropped-PD unrestricted-F1 12.76±1.41, Cropped-PD restricted-F1 14.19±1.48, PP2020 unrestricted-F1 17.30±2.06, PP2020 restricted-F1 57.88±1.63
[ABL] A9: pv_color_f1 99.09±0.13, Cropped-PD unrestricted-F1 19.64±1.34, Cropped-PD restricted-F1 20.68±1.67, PP2020 unrestricted-F1 38.42±2.48, PP2020 restricted-F1 65.00±6.46
[CV] efficientnet_b0: outer_test_f1 99.38±0.14
[CV] resnet18: outer_test_f1 98.90±0.18
[DS] efficientnet_b0 5% of train pool: test_f1 90.37±0.03
[DS] efficientnet_b0 10% of train pool: test_f1 95.22±0.53
[DS] efficientnet_b0 20% of train pool: test_f1 97.35±0.45
[DS] efficientnet_b0 50% of train pool: test_f1 98.71±0.42
[DS] efficientnet_b0 80% of train pool: test_f1 99.41±0.05
[DS] efficientnet_b0 100% of train pool: test_f1 99.43±0.06
[DS] resnet18 5% of train pool: test_f1 89.07±0.20
[DS] resnet18 10% of train pool: test_f1 94.19±0.13
[DS] resnet18 20% of train pool: test_f1 96.48±0.07
[DS] resnet18 50% of train pool: test_f1 97.85±0.26
[DS] resnet18 80% of train pool: test_f1 98.65±0.10
[DS] resnet18 100% of train pool: test_f1 99.04±0.05

Result records: 97
Reused records: 6
Distinct training executions represented: 91
Pretrained weights: convnext_tiny.in12k_ft_in1k, efficientnet_b0.ra_in1k, mobilenetv3_large_100.ra_in1k, resnet18.a1_in1k, resnet50.a1_in1k, vit_small_patch16_224.augreg_in21k_ft_in1k