### Classification and calibration

| Method | Accuracy % | Macro-F1 % | ECE % | NLL | AURC % |
| --- | --- | --- | --- | --- | --- |
| Softmax | 76.70 | 65.91 | 4.84 | 0.607 | 8.59 |
| Temperature scaling (T = 1.10) | 76.70 | 65.91 | 3.07 | 0.602 | 8.57 |
| MC Dropout (10 passes) | 76.60 | 65.30 | 2.50 | 0.602 | 8.76 |

### News text

| Method | AUROC | Confidence on statements % | Confidence on news % | News above 90% |
| --- | --- | --- | --- | --- |
| Softmax | 0.485 | 81.17 | 83.74 | 54.00 |
| Temperature scaling (T = 1.10) | 0.494 | 79.14 | 80.94 | 43.25 |
| MC Dropout (10 passes) | 0.531 | 78.67 | 82.43 | 45.50 |

### Deferral

| Method | Target % | Deferred % | Accuracy, all % | Accuracy, kept % | Caught % |
| --- | --- | --- | --- | --- | --- |
| Softmax | 10 | 11.00 | 76.70 | 81.01 | 27.47 |
| Softmax | 15 | 14.70 | 76.70 | 81.83 | 33.48 |
| Softmax | 20 | 19.80 | 76.70 | 84.16 | 45.49 |
| Temperature scaling (T = 1.10) | 10 | 11.10 | 76.70 | 80.99 | 27.47 |
| Temperature scaling (T = 1.10) | 15 | 14.60 | 76.70 | 81.62 | 32.62 |
| Temperature scaling (T = 1.10) | 20 | 19.00 | 76.70 | 84.20 | 45.06 |
| MC Dropout (10 passes) | 10 | 11.60 | 76.60 | 81.56 | 30.34 |
| MC Dropout (10 passes) | 15 | 15.60 | 76.60 | 82.58 | 37.18 |
| MC Dropout (10 passes) | 20 | 21.20 | 76.60 | 83.63 | 44.87 |
