# MobileViT-Small Transfer Learning: Experimental Results

| Seed | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 13 | 0.844435 | 0.913212 | 0.874198 | 0.821065 |
| 43 | 13 | 0.860138 | 0.926166 | 0.901611 | 0.856794 |
| 44 | 14 | 0.846377 | 0.919689 | 0.859252 | 0.832596 |

Across the three runs, the mean test macro-F1 was **0.8368 ± 0.0182**. Seed 43 produced the best result, with a test accuracy of **0.9262** and a test macro-F1 of **0.8568**. Seed 42 produced the lowest test macro-F1 (**0.8211**). Overall, the model achieved consistent performance across the three seeds.

## Confusion Matrix

![MobileViT-Small test confusion matrix](mobilevit_small_confusion_matrix.png)

| True \ Predicted | Hard | Line | Pellet | Foam |
| --- | ---: | ---: | ---: | ---: |
| Hard | 1,603 | 10 | 109 | 0 |
| Line | 0 | 277 | 0 | 5 |
| Pellet | 14 | 0 | 183 | 31 |
| Foam | 16 | 1 | 0 | 67 |

The matrix is summed across the three test runs. The most frequent error was the misclassification of **hard** particles as **pellet** particles (109 predictions), followed by **pellet** particles classified as **foam** (31 predictions).
