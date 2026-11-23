# Phase 5.3

**[Open the main notebook](5.3_fine_tuning_comparison.ipynb)**

The 90 matched full-network Fine-tune fits against the accepted Freeze baseline.

The notebook contains inline code, accepted result tables and figures. Run it from top to bottom using the project Python 3.12 environment. Default execution reviews accepted results; optional single-condition training is disabled. Existing per-model notebooks retain their original execution behavior.

[English report](REPORT.md)

Current data: 2,654 training, 674 validation and 772 test originals; shared deduplicated Bilinear input. Only training images are augmented. The existing test set has historical access.

`runs/` retains current accepted results. Small historical comparison CSV baselines are kept where unchanged reporting code needs them. Superseded weights, exports and smoke results are in the external project archive.
