# Microplastics Capstone

Start with one notebook for each study:

- [1: preprocessing](1_image_preprocessing/1_image_preprocessing.ipynb)
- [2: model and strategy comparison](2_method_exploration/2_method_exploration.ipynb)
- [3: imbalance policies](3_class_imbalance_handling/3_class_imbalance_handling.ipynb)
- [4: input resolution](4_input_resolution_comparison/efficientnet_b0_freeze_bilinear_resolution_224_vs_320.ipynb)
- [5.1: augmentation policies](5_augmentation_strategy_and_data_efficiency/5.1_augmentation_strategy_comparison/5.1_augmentation_strategy_comparison.ipynb)
- [5.2: data efficiency](5_augmentation_strategy_and_data_efficiency/5.2_data_efficiency_experiment/5.2_data_efficiency_experiment.ipynb)
- [5.3: Freeze versus Fine-tune](5_augmentation_strategy_and_data_efficiency/5.3_fine_tuning_comparison/5.3_fine_tuning_comparison.ipynb)
- [6.1: ML versus DL](6_comprehensive_evaluation/6.1_ml_vs_deep_learning_comparison/6.1_ml_vs_deep_learning_comparison.ipynb)

Use the project Python 3.12 environment and `requirements.txt`. New overview notebooks contain executed outputs and review accepted results by default. Existing per-condition notebooks retain their original training behavior; read their first cells before execution.

The shared dataset is under `1_image_preprocessing/1.3_image_dataset/`. Current accepted runs retain all validation/test predictions, required model weights and cross-stage caches. Historical comparison CSVs needed by unchanged report-generation code remain available.

`dataset_protocol.py`, `dedup_workflow.py` and `deduplication_revision/` are shared data/execution dependencies, not additional experiment entry points. `python -B test_dedup_protocol.py` verifies the shared contract.

[Historical archive](../Microplastics-capstone_archive/project_cleanup_20261122T200936780107Z/history/) and [retired exports](../Microplastics-capstone_archive/project_cleanup_20261122T200936780107Z/retired/) are stored outside this project. Byte-identical recipe sources needed by current code remain under `deduplication_revision/recipe_sources/`. The cleanup mapping and checks are in `deduplication_revision/organization.json`.
