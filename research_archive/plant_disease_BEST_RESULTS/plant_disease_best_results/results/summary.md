# Summary (full run)
GPU: NVIDIA GeForce RTX 5070 | AMP BF16 | torch 2.13.0+cu132
Split fingerprint: ec52714e60
Train/val/test: 9229/1629/10858

[CMP] convnext_tiny: test_f1 98.97±0.04, PlantDoc F1 29.96±1.78, PlantPath2020 F1 66.88±6.27
[CMP] efficientnet_b0: test_f1 98.47±0.11, PlantDoc F1 17.63±0.43, PlantPath2020 F1 52.15±3.00
[CMP] mobilenetv3_large_100: test_f1 97.88±0.39, PlantDoc F1 17.21±0.48, PlantPath2020 F1 60.69±6.28
[CMP] resnet18: test_f1 98.03±0.05, PlantDoc F1 18.94±0.13, PlantPath2020 F1 57.60±3.26
[CMP] resnet50: test_f1 98.41±0.04, PlantDoc F1 22.75±0.38, PlantPath2020 F1 57.88±12.74
[CMP] vit_small_patch16_224: test_f1 98.85±0.19, PlantDoc F1 28.28±0.86, PlantPath2020 F1 65.92±6.44
[ABL] A0: pv_color_f1 98.03±0.05, PlantDoc F1 18.94±0.13, PlantPath2020 F1 57.60±3.26
[ABL] A1: pv_color_f1 90.72±0.18, PlantDoc F1 7.91±0.51, PlantPath2020 F1 30.33±1.63
[ABL] A2: pv_color_f1 81.47±0.28, PlantDoc F1 13.84±0.35, PlantPath2020 F1 18.31±0.24
[ABL] A3: pv_color_f1 97.62±0.04, PlantDoc F1 18.12±1.88, PlantPath2020 F1 55.80±7.27
[ABL] A4: pv_color_f1 98.14±0.07, PlantDoc F1 18.68±0.88, PlantPath2020 F1 55.99±3.77
[ABL] A5: pv_color_f1 98.06±0.17, PlantDoc F1 18.56±0.62, PlantPath2020 F1 54.30±1.61
[ABL] A6: pv_color_f1 97.31±0.44, PlantDoc F1 19.91±0.31, PlantPath2020 F1 59.51±7.23
[ABL] A7: pv_color_f1 79.57±1.62, PlantDoc F1 17.40±0.52, PlantPath2020 F1 45.84±2.09
[ABL] A8: pv_color_f1 96.69±0.13, PlantDoc F1 13.45±1.54, PlantPath2020 F1 59.16±3.48
[ABL] A9: pv_color_f1 97.99±0.08, PlantDoc F1 18.46±0.73, PlantPath2020 F1 65.19±3.01
[CV] efficientnet_b0: val_f1 98.51±0.37
[CV] resnet18: val_f1 97.98±0.33
Pretrained weights: convnext_tiny.in12k_ft_in1k, efficientnet_b0.ra_in1k, mobilenetv3_large_100.ra_in1k, resnet18.a1_in1k, resnet50.a1_in1k, vit_small_patch16_224.augreg_in21k_ft_in1k
[DS] efficientnet_b0 5%: test_f1 94.05±1.05
[DS] efficientnet_b0 10%: test_f1 96.99±0.19
[DS] efficientnet_b0 20%: test_f1 98.47±0.11
[DS] efficientnet_b0 50%: test_f1 99.28±0.06
[DS] efficientnet_b0 80%: test_f1 99.69±0.03
[DS] resnet18 5%: test_f1 90.12±1.64
[DS] resnet18 10%: test_f1 96.25±0.43
[DS] resnet18 20%: test_f1 98.03±0.05
[DS] resnet18 50%: test_f1 99.15±0.05
[DS] resnet18 80%: test_f1 99.52±0.03