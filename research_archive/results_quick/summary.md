# Summary (QUICK test)
GPU: NVIDIA GeForce RTX 5070 | AMP BF16 | torch 2.13.0+cu132
Split fingerprint: ec52714e60
Train/val/test: 1846/815/543

[CMP] mobilenetv3_large_100: test_f1 49.32±0.00, PlantDoc F1 10.34±0.00, PlantPath2020 F1 23.90±0.00
[CMP] resnet18: test_f1 6.56±0.00, PlantDoc F1 3.23±0.00, PlantPath2020 F1 22.03±0.00
[ABL] A0: pv_color_f1 5.72±0.00, PlantDoc F1 3.31±0.00, PlantPath2020 F1 21.52±0.00
[ABL] A1: pv_color_f1 2.17±0.00, PlantDoc F1 1.07±0.00, PlantPath2020 F1 15.97±0.00
[ABL] A7: pv_color_f1 3.45±0.00, PlantDoc F1 2.76±0.00, PlantPath2020 F1 28.03±0.00
[CV] resnet18: val_f1 5.98±0.73
Pretrained weights: mobilenetv3_large_100.ra_in1k, resnet18.a1_in1k
[DS] resnet18 5%: test_f1 2.82±0.00
[DS] resnet18 20%: test_f1 6.56±0.00