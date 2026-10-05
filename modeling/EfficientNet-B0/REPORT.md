# EfficientNet-B0 Transfer Learning: Experimental Results

| Seed | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 8 | 0.855169 | 0.909326 | 0.895723 | 0.838432 |
| 43 | 3 | 0.794599 | 0.817358 | 0.875251 | 0.735762 |
| 44 | 9 | 0.859053 | 0.915803 | 0.889270 | 0.840336 |

Across the three runs, the mean test macro-F1 was **0.8048 ± 0.0598**. Seed 44 produced the best result, with a test accuracy of **0.9158** and a test macro-F1 of **0.8403**. Seed 43 produced the lowest test macro-F1 (**0.7358**). Overall, the results varied noticeably across seeds, indicating sensitivity to random initialization and training order.

## Confusion Matrix

![EfficientNet-B0 test confusion matrix](efficientnet_b0_confusion_matrix.png)

| True \ Predicted | Hard | Line | Pellet | Foam |
| --- | ---: | ---: | ---: | ---: |
| Hard | 1,490 | 35 | 166 | 31 |
| Line | 3 | 279 | 0 | 0 |
| Pellet | 6 | 0 | 204 | 18 |
| Foam | 15 | 2 | 0 | 67 |

The matrix is summed across the three test runs. The most frequent error was the misclassification of **hard** particles as **pellet** particles (166 predictions).
