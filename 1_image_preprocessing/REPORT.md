# Phase 1: Deduplication and Interpolation

[Open the executable notebook](1_image_preprocessing.ipynb)

The published 4,795 files contain 695 duplicate Hard training copies. The canonical dataset has 4,100 unique contents: 2,654 training, 674 validation and 772 test images. The existing source-group split is retained.

The input pipeline is RGB conversion, median-border square padding and Bilinear resizing to 224 x 224. The shared manifest and exact input bytes remain unchanged. Published raw files are retained for rebuilding and auditing.

| Method | Validation Macro-F1: mean +/- sample SD | Preprocessing ms/image |
|---|---:|---:|
| Lanczos | 0.8942 +/- 0.0187 | 0.764 |
| Bicubic | 0.8938 +/- 0.0328 | 0.910 |
| Bilinear | 0.8881 +/- 0.0073 | 0.705 |
| Cubic_B-spline | 0.8839 +/- 0.0297 | 8.302 |
| Nearest | 0.8830 +/- 0.0116 | 0.506 |
| Hamming | 0.8735 +/- 0.0172 | 9.263 |
| Mitchell-Netravali | 0.8674 +/- 0.0145 | 9.892 |

![Verified interpolation comparison](1.2_initial_screening/verified_comparison/comparison.png)

The values come from 21 verified fits (seven methods x three seeds). Lanczos has the highest observed validation mean. Bilinear is selected as the practical project input within the existing 0.01 tolerance, with a gap of 0.006054 to the highest mean. This does not establish equivalence or claim that Bilinear has the highest score.

[Selection record](selection.json) | [Manifest](1.3_image_dataset/deduplication/dataset_manifest.csv) | [Fit-level scores](1.2_initial_screening/verified_comparison/experiment_log.csv)

The original Chinese audit report and method-level source notebooks are retained because the stage-1 integrity checker uses them. Historical previews and old Bilinear exports are archived.
