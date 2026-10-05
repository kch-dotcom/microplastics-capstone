# ResNet-18 Transfer Learning: Experimental Results

| Seed | Best epoch | Validation macro-F1 | Test accuracy | Test balanced accuracy | Test macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 6 | 0.889859 | 0.941710 | 0.889487 | 0.887127 |
| 43 | 13 | 0.858794 | 0.928756 | 0.899333 | 0.863883 |
| 44 | 5 | 0.857535 | 0.871762 | 0.895000 | 0.812200 |

Across the three runs, the mean test macro-F1 was **0.8544 ± 0.0384**. Seed 42 produced the best result, with a test accuracy of **0.9417** and a test macro-F1 of **0.8871**. Seed 44 produced the lowest test macro-F1 (**0.8122**). Overall, the model achieved strong classification performance, although the variation among seeds indicates some sensitivity to random initialization and training order.

## Confusion Matrix

![ResNet-18 test confusion matrix](resnet18_confusion_matrix.png)

| True \ Predicted | Hard | Line | Pellet | Foam |
| --- | ---: | ---: | ---: | ---: |
| Hard | 1,574 | 19 | 117 | 12 |
| Line | 1 | 281 | 0 | 0 |
| Pellet | 24 | 0 | 193 | 11 |
| Foam | 13 | 2 | 0 | 69 |

The matrix is summed across the three test runs. The most frequent error was the misclassification of **hard** particles as **pellet** particles (117 predictions).
