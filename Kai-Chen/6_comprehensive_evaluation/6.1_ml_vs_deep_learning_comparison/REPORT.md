# 6.1 Traditional ML versus Deep Learning: Experimental Report

[Executable experiment notebook](6.1_ml_vs_deep_learning_comparison.ipynb)

## Research questions and scope

**RQ1:** How do Random Forest and SVM with fixed handcrafted features compare with the specified pretrained deep-learning recipes? **RQ2:** Within each backbone, how does direct fine-tuning compare with freezing the backbone? This study compares eight predefined conditions. It does not test statistical equivalence or isolate parameter unfreezing from all accompanying recipe changes.

## Data and fixed protocol

| Split | Hard | Line | Pellet | Foam | Total |
|---|---|---|---|---|---|
| Training | 1746 | 477 | 317 | 114 | 2654 |
| Validation | 472 | 88 | 76 | 38 | 674 |
| Test | 574 | 94 | 76 | 28 | 772 |

The canonical deduplicated manifest fixes the source-group split. Images are converted to RGB, padded to a square with the median border color, and resized to 224 x 224 with Bilinear interpolation. Validation and test use each original once, with no augmentation or test-time augmentation. Class weights are calculated from original training counts as N / (4 n_c).

| Setting | Random Forest / SVM | Freeze | Direct fine-tune |
|---|---|---|---|
| Representation | 6,142 fixed handcrafted features | ImageNet-pretrained backbone | ImageNet-pretrained backbone |
| Training input | 10,616 entries: four flip views per training original | 2,654 originals/epoch; random horizontal/vertical flips | Same as Freeze |
| Trainable parameters | Classifier | Classification head | Full network |
| Optimization | RF: 500 trees; SVM: scaled RBF kernel | Adam; learning rate 0.001 | Adam; learning rate 0.0001 |
| DL training budget | Not applicable | 15 epochs; batch size 32 | 15 epochs; batch size 32 |
| Backbone mode | Not applicable | Evaluation mode; fixed statistics | Training mode; updating statistics |
| Repeated fits | RF: seeds 42/43/44; SVM: one deterministic fit | Seeds 42/43/44 | Seeds 42/43/44 |

The handcrafted vector concatenates HOG (6,084 dimensions; 9 orientations, 16 x 16 cells, 2 x 2 blocks, L2-Hys), uniform LBP (10 normalized bins; P=8, R=1), and HSV histograms (16 normalized bins per channel; 48 dimensions). SVM standardization is fitted only on training entries; no PCA or feature selection is used. RF searches max_depth={20,None}, min_samples_leaf={1,3}, and max_features={sqrt,0.2}: eight configurations times three seeds, or 24 fits. SVM searches C={0.1,1,10} and gamma={0.1,1,10} times gamma_scale: nine deterministic fits. The selected RF uses max_depth=20, min_samples_leaf=1, and max_features=sqrt. The selected SVM uses C=10 and gamma=0.00016281341566456414. The 18 accepted DL fits retain their original model-specific normalization, seeded initialization and validation checkpoint selection. Tuning opportunities and training presentation counts are not equal across algorithm families.

## Model comparison

| Model | Validation Macro-F1 | Test Macro-F1 | Test Balanced Accuracy | Test Accuracy |
|---|---|---|---|---|
| RF | 0.8634 +/- 0.0059 | 0.8310 +/- 0.0124 | 0.8088 +/- 0.0151 | 0.9050 +/- 0.0061 |
| SVM | 0.8243 (one fit) | 0.8356 (one fit) | 0.8193 (one fit) | 0.9197 (one fit) |
| ResNet-18 / Freeze | 0.8844 +/- 0.0009 | 0.8538 +/- 0.0097 | 0.8873 +/- 0.0169 | 0.9180 +/- 0.0007 |
| ResNet-18 / Fine-tune | 0.8836 +/- 0.0177 | 0.8506 +/- 0.0146 | 0.8867 +/- 0.0086 | 0.9244 +/- 0.0042 |
| EfficientNet-B0 / Freeze | 0.8838 +/- 0.0037 | 0.8622 +/- 0.0140 | 0.9023 +/- 0.0144 | 0.9236 +/- 0.0022 |
| EfficientNet-B0 / Fine-tune | 0.8379 +/- 0.0379 | 0.8170 +/- 0.0533 | 0.8778 +/- 0.0316 | 0.9016 +/- 0.0375 |
| MobileViT-Small / Freeze | 0.8476 +/- 0.0031 | 0.8249 +/- 0.0053 | 0.8952 +/- 0.0021 | 0.9024 +/- 0.0079 |
| MobileViT-Small / Fine-tune | 0.8356 +/- 0.0210 | 0.8317 +/- 0.0108 | 0.8842 +/- 0.0117 | 0.9050 +/- 0.0139 |

Values are means +/- sample SD across three fitted seeds, except SVM, which has one deterministic fit and no seed SD estimate. Model and hyperparameter choices use validation Macro-F1 only; an exact tie follows the prespecified simpler-configuration rule. DL checkpoints use the highest validation Macro-F1, retaining the earliest epoch on an exact tie.

![Validation and test model comparison](results/report_assets/figures/model_comparison.png)

*Figure 1. Both panels use the same 0.70-1.00 scale. Error bars show sample SD across seeds, not confidence intervals. SVM has no error bar estimate.*

## RQ1: observed performance difference

Validation selects **RF** (Macro-F1 0.8634) and **ResNet-18 / Freeze** (0.8844) within their respective families. Their test Macro-F1 values are **0.8310** and **0.8538**. The RF-minus-selected-DL difference is **-0.0228**, with an exploratory 95% source-group bootstrap interval of **[-0.0896, +0.0236]**. The selected DL recipe has the higher observed score, but these data do not establish a reliable performance gap or equivalence. The largest descriptive test Macro-F1 in the full table is EfficientNet-B0 / Freeze (0.8622); it is not substituted for the validation-selected model. Likewise, SVM's test score exceeds RF's despite RF having the higher validation score. These are candidate-specific comparisons; the DL recipes also use external ImageNet pretraining.

## RQ2: Freeze versus direct fine-tuning

Each difference is Fine-tune minus Freeze, paired by backbone and seed.

| Backbone | Validation delta: mean +/- SD | Test delta: mean +/- SD | Test deltas: seeds 42 / 43 / 44 |
|---|---|---|---|
| ResNet-18 | -0.0008 +/- 0.0168 | -0.0033 +/- 0.0192 | +0.0187, -0.0168, -0.0118 |
| EfficientNet-B0 | -0.0459 +/- 0.0374 | -0.0452 +/- 0.0441 | -0.0962, -0.0200, -0.0195 |
| MobileViT-Small | -0.0120 +/- 0.0213 | +0.0068 +/- 0.0161 | +0.0103, +0.0208, -0.0108 |

Fine-tuning has no consistent advantage across backbones and seeds. EfficientNet-B0 has lower fine-tuning test Macro-F1 in all three seeds; ResNet-18 has mixed signs; MobileViT-Small has a small positive test mean but mixed seed-level signs. All three test strategy-difference intervals below include zero. The comparison concerns complete recipes, including learning rate, backbone mode, BatchNorm behavior and architecture-specific stochastic layers; it is not a causal estimate of unfreezing alone.

![Freeze and fine-tuning differences](results/report_assets/figures/strategy_differences.png)

*Figure 2. Dots are differences between fitted-model mean Macro-F1 values; whiskers are exploratory 95% source-group bootstrap intervals. The two panels use identical horizontal limits. These intervals differ from the seed SDs in the table.*

| Comparison | Split | Macro-F1 delta | Exploratory 95% interval | Valid replicates |
|---|---|---|---|---|
| RF minus ResNet-18 / Freeze | Validation | -0.0210 | [-0.0736, +0.0100] | 2000 |
| ResNet-18 / Fine-tune minus ResNet-18 / Freeze | Validation | -0.0008 | [-0.0450, +0.0341] | 2000 |
| EfficientNet-B0 / Fine-tune minus EfficientNet-B0 / Freeze | Validation | -0.0459 | [-0.1040, -0.0187] | 2000 |
| MobileViT-Small / Fine-tune minus MobileViT-Small / Freeze | Validation | -0.0120 | [-0.0533, +0.0199] | 2000 |
| RF minus ResNet-18 / Freeze | Test | -0.0228 | [-0.0896, +0.0236] | 2000 |
| ResNet-18 / Fine-tune minus ResNet-18 / Freeze | Test | -0.0033 | [-0.0443, +0.0632] | 2000 |
| EfficientNet-B0 / Fine-tune minus EfficientNet-B0 / Freeze | Test | -0.0452 | [-0.0902, +0.0300] | 2000 |
| MobileViT-Small / Fine-tune minus MobileViT-Small / Freeze | Test | +0.0068 | [-0.0208, +0.0489] | 2000 |

## Class-level diagnostics

The following means describe the same fitted models and original-only test predictions. SVM has one fit; the other conditions average three seeds. Class recall complements overall accuracy in this imbalanced dataset. RF's test pellet recall is notably lower than that of the selected frozen ResNet-18.

### Test recall by class

| Model | Hard | Line | Pellet | Foam |
|---|---|---|---|---|
| RF | 0.9419 | 1.0000 | 0.5789 | 0.7143 |
| SVM | 0.9495 | 0.9574 | 0.7632 | 0.6071 |
| ResNet-18 / Freeze | 0.9257 | 0.9965 | 0.7939 | 0.8333 |
| ResNet-18 / Fine-tune | 0.9350 | 0.9965 | 0.7939 | 0.8214 |
| EfficientNet-B0 / Freeze | 0.9251 | 1.0000 | 0.8509 | 0.8333 |
| EfficientNet-B0 / Fine-tune | 0.9048 | 1.0000 | 0.7851 | 0.8214 |
| MobileViT-Small / Freeze | 0.8955 | 1.0000 | 0.8640 | 0.8214 |
| MobileViT-Small / Fine-tune | 0.9065 | 0.9929 | 0.8158 | 0.8214 |

### Test f1 by class

| Model | Hard | Line | Pellet | Foam |
|---|---|---|---|---|
| RF | 0.9381 | 0.9112 | 0.6414 | 0.8333 |
| SVM | 0.9520 | 0.8780 | 0.7891 | 0.7234 |
| ResNet-18 / Freeze | 0.9468 | 0.9641 | 0.7175 | 0.7870 |
| ResNet-18 / Fine-tune | 0.9572 | 0.9877 | 0.7014 | 0.7559 |
| EfficientNet-B0 / Freeze | 0.9522 | 0.9826 | 0.7264 | 0.7876 |
| EfficientNet-B0 / Fine-tune | 0.9451 | 0.9829 | 0.6445 | 0.6954 |
| MobileViT-Small / Freeze | 0.9385 | 0.9544 | 0.7062 | 0.7007 |
| MobileViT-Small / Fine-tune | 0.9425 | 0.9758 | 0.6649 | 0.7437 |

![Test recall by class](results/report_assets/figures/per_class_recall.png)

*Figure 3. Each cell is mean test recall for one class. The color scale is fixed at 0-1.*

![Test confusion matrices](results/ml_dl_comparison/runs/20261122T074703823622Z/confusion_matrices.png)

*Figure 4. Cell annotations are mean counts across fitted seeds (one fit for SVM); color intensity is row-normalized. Rows are true classes and columns are predictions. The original accepted figure is reused unchanged.*

## Uncertainty and limitations

Bootstrap resampling draws complete source groups with replacement, using identical draws across every model in a comparison. For each draw, Macro-F1 is calculated per fitted seed and then averaged, without ensembling predictions. Draws missing a class are discarded. Each split uses 2,000 valid replicates and at most 20,000 attempts, with seed 20261122. Validation required 3,171 attempts and test required 2,555. These intervals condition on the existing fitted models and validation choices; they do not include retraining, model-selection uncertainty or unknown source dependence. No formal significance or equivalence claim is made.

| Test class | Images | Recorded source groups |
|---|---|---|
| Foam | 28 | 2 |
| Hard | 574 | 5 |
| Line | 94 | 5 |
| Pellet | 76 | 2 |

The test split has 11 recorded source groups. Foam and pellet each occur in only two groups, limiting uncertainty assessment. The test set has historical access and is not a newly untouched independent final evaluation. Three training seeds reflect training variation on one fixed split. Differences in feature representation, external pretraining, augmentation presentation counts and tuning budgets limit broad algorithm-family conclusions. Historical timing protocols differ, so no speed-superiority claim is made.

## Reproducibility and source records

The accepted run is `results/ml_dl_comparison/runs/20261122T074703823622Z`. It retains all 33 completed ML candidate records and their validation predictions, 18 reused DL fits, selected-model predictions, feature arrays, selected model artifacts and immutable source snapshots. Unselected ML weights are retained in the project archive. The original acceptance verified 44 validation/test metric records, reloaded all four selected ML models, and checked training-only scaling. The reused DL audit loaded all 18 checkpoints and verified paired initialization, data identity, training budgets, checkpoint selection and saved validation predictions. New ML test features and predictions were generated after the validation/model hash lock; DL test predictions are explicitly historical. The presentation update adds these English entry documents and derived figures without rerunning training or editing locked artifacts.

[Accepted run](results/ml_dl_comparison/runs/20261122T074703823622Z/acceptance.json) | [Validation/model lock](results/ml_dl_comparison/runs/20261122T074703823622Z/evaluation_lock.json) | [DL reuse audit](results/ml_dl_comparison/runs/20261122T074703823622Z/reuse_audit.json) | [Tuning records](results/ml_dl_comparison/runs/20261122T074703823622Z/tuning.csv) | [Per-fit metrics](results/ml_dl_comparison/runs/20261122T074703823622Z/metrics_by_run.csv) | [Per-class source metrics](results/ml_dl_comparison/runs/20261122T074703823622Z/per_class_metrics.csv) | [Bootstrap source results](results/ml_dl_comparison/runs/20261122T074703823622Z/difference_intervals.csv)

[Derived metric summary](results/report_assets/tables/metric_summary.csv) | [Derived per-class summary](results/report_assets/tables/per_class_summary.csv) | [Derived paired summary](results/report_assets/tables/strategy_summary.csv)
