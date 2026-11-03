# Input resolution comparison: 224 vs 320

EfficientNet-B0 / frozen backbone and BatchNorm / bilinear / unweighted cross entropy / no augmentation.
Three paired seeds (42, 43, 44), 15 epochs, batch size 32, Adam lr=0.001. Best checkpoint selected by validation Macro-F1.

| Input | Validation Macro-F1 | Test Macro-F1 | Mean train+validation time |
| --- | --- | --- | --- |
| 224 | 0.9391 ± 0.0022 | 0.9003 ± 0.0078 | 3.65 min |
| 320 | 0.9520 ± 0.0021 | 0.9150 ± 0.0061 | 5.85 min |

All three paired validation differences favor 320; mean improvement is 1.29 percentage points. This is one fixed group split, not evidence across independent splits. Test metrics are descriptive; the test set has been examined previously.

Both input sizes were regenerated independently from original crops. Regenerated 224 pixels differ slightly from historical images; use the fresh 224 control, not the historical score. Per-image differences and original SHA-256 values are in source_manifest.csv.

Run the notebook from a local project containing stages 1 and 2. Adjust PROJECT_ROOT to your local project path. The notebook verifies the fixed phase-2 split SHA-256 and generates a new timestamped run directory. CUDA is required.

Completed run: `runs/20261103T155057845541Z/`. GitHub contains the executed notebook, metrics, manifests, plots, and six checkpoints stored through Git LFS. Generated image datasets are reproducible and are included in the complete Drive archive instead of duplicated in Git.

Full backup, including both generated datasets and all six checkpoints: [Google Drive experiment folder](https://drive.google.com/drive/folders/1MHQ0N_3frYJKY-fNqKbLaUWfkNS9BNXL).
