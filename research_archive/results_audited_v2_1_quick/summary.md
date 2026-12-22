# Summary (QUICK smoke test)
GPU: NVIDIA GeForce RTX 5070 | AMP BF16 | torch 2.13.0+cu132
Protocol: audited_v2_1_leaf_grouped | signature=35f9d41266ae237f | resize=center_crop | deterministic=True
Split fingerprint: 0520e5ade858a5c8
Training pool/main-train/val/test: 37274/1506/2095/1041
Main optimizer subset: 4.04% of training pool; 2.77% of full dataset

[CMP] mobilenetv3_large_100: test_f1 44.25±0.00, Cropped-PD unrestricted-F1 6.91±0.00, Cropped-PD restricted-F1 8.39±0.00, PP2020 unrestricted-F1 5.68±0.00, PP2020 restricted-F1 23.10±0.00
[CMP] resnet18: test_f1 6.81±0.00, Cropped-PD unrestricted-F1 2.64±0.00, Cropped-PD restricted-F1 3.01±0.00, PP2020 unrestricted-F1 0.58±0.00, PP2020 restricted-F1 20.69±0.00
[ABL] A0: pv_color_f1 6.81±0.00, Cropped-PD unrestricted-F1 2.64±0.00, Cropped-PD restricted-F1 3.01±0.00, PP2020 unrestricted-F1 0.58±0.00, PP2020 restricted-F1 20.69±0.00
[ABL] A1: pv_color_f1 65.49±0.00, Cropped-PD unrestricted-F1 5.54±0.00, Cropped-PD restricted-F1 5.76±0.00, PP2020 unrestricted-F1 2.54±0.00, PP2020 restricted-F1 27.27±0.00
[ABL] A7: pv_color_f1 4.74±0.00, Cropped-PD unrestricted-F1 1.39±0.00, Cropped-PD restricted-F1 2.13±0.00, PP2020 unrestricted-F1 0.00±0.00, PP2020 restricted-F1 19.70±0.00
[CV] resnet18: outer_test_f1 75.05±4.16
[DS] resnet18 20% of train pool: test_f1 6.81±0.00

Result records: 8
Reused records: 1
Distinct training executions represented: 7
Pretrained weights: mobilenetv3_large_100.ra_in1k, resnet18.a1_in1k