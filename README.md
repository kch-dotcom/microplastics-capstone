# Microplastics Capstone

This computer vision capstone classifies cropped microplastic particle images from DeepParticle MICRO into four morphology classes. The classes are hard fragments, lines, pellets, and foam. The experiments compare image preprocessing, transfer learning, and training-data strategies. They also benchmark Random Forest and SVM with handcrafted image features against pretrained ResNet-18, EfficientNet-B0, and MobileViT-Small models.

## Reports

- [Final report in English](https://github.com/kch-dotcom/microplastics-capstone/blob/main/7_report/Microplastics_Final_Report_EN.docx)
- [最终报告中文版](https://github.com/kch-dotcom/microplastics-capstone/blob/main/7_report/%E5%BE%AE%E5%A1%91%E6%96%99%E5%9B%BE%E5%83%8F%E5%88%86%E7%B1%BB%E9%A1%B9%E7%9B%AE%E6%9C%80%E7%BB%88%E6%8A%A5%E5%91%8A_%E4%B8%AD%E6%96%87%E7%89%88.docx)
- [Research questions and answers](https://github.com/kch-dotcom/microplastics-capstone/blob/main/7_report/Microplastics_RQ1_RQ5_Answers_EN.docx)

## Experiment notebooks

| Study | Notebook |
| --- | --- |
| Image preprocessing and resize methods | [1. Image preprocessing](https://github.com/kch-dotcom/microplastics-capstone/blob/main/1_image_preprocessing/1_image_preprocessing.ipynb) |
| Backbone and transfer-learning recipes | [2. Method exploration](https://github.com/kch-dotcom/microplastics-capstone/blob/main/2_method_exploration/2_method_exploration.ipynb) |
| Class weighting, oversampling, and minority-class augmentation | [3. Class imbalance](https://github.com/kch-dotcom/microplastics-capstone/blob/main/3_class_imbalance_handling/3_class_imbalance_handling.ipynb) |
| 224 × 224 versus 320 × 320 inputs | [4. Input resolution](https://github.com/kch-dotcom/microplastics-capstone/blob/main/4_input_resolution_comparison/efficientnet_b0_freeze_bilinear_resolution_224_vs_320.ipynb) |
| Training-data policies | [5.1. Augmentation strategies](https://github.com/kch-dotcom/microplastics-capstone/blob/main/5_augmentation_strategy_and_data_efficiency/5.1_augmentation_strategy_comparison/5.1_augmentation_strategy_comparison.ipynb) |
| Performance at different training-set sizes | [5.2. Data efficiency](https://github.com/kch-dotcom/microplastics-capstone/blob/main/5_augmentation_strategy_and_data_efficiency/5.2_data_efficiency_experiment/5.2_data_efficiency_experiment.ipynb) |
| Frozen backbones versus fine-tuning | [5.3. Fine-tuning comparison](https://github.com/kch-dotcom/microplastics-capstone/blob/main/5_augmentation_strategy_and_data_efficiency/5.3_fine_tuning_comparison/5.3_fine_tuning_comparison.ipynb) |
| Random Forest and SVM versus pretrained deep models | [6.1. ML versus deep learning](https://github.com/kch-dotcom/microplastics-capstone/blob/main/6_comprehensive_evaluation/6.1_ml_vs_deep_learning_comparison/6.1_ml_vs_deep_learning_comparison.ipynb) |

The study notebooks and reports are on the [`main` branch](https://github.com/kch-dotcom/microplastics-capstone/tree/main). The repository also includes an earlier [transfer-learning implementation](transfer-learning-models/) and a [bilinear dataset export](final_upsample-20261005T224557Z-1-001/).

## Dataset and evaluation

The deduplicated dataset contains 4,100 particle crops, with 2,654 for training, 674 for validation, and 772 for test. The project preserves the original source-group assignments across these splits. The image data, split manifest, and duplicate inventory are in the [dataset directory](https://github.com/kch-dotcom/microplastics-capstone/tree/main/1_image_preprocessing/1.3_image_dataset). See the [dataset publication](https://figshare.com/articles/dataset/DeepParticle_dataset_MICRO_MESO_MACRO_2022_/26511253) and [associated paper](https://doi.org/10.3389/fenvs.2024.1386292) for the original data and collection method.

- With a frozen EfficientNet-B0 backbone, increasing the input from 224 × 224 to 320 × 320 raised mean validation macro-F1 from **0.9395** to **0.9518** across three seeds. [Resolution study](https://github.com/kch-dotcom/microplastics-capstone/blob/main/4_input_resolution_comparison/runs/dedup_20261121_v1/REPORT.md)
- In the ML versus deep-learning comparison, validation selected Random Forest and frozen ResNet-18 from their respective model families. Their test macro-F1 scores were **0.8310** and **0.8538**. The exploratory 95% source-group bootstrap interval for their difference included zero. [Model comparison report](https://github.com/kch-dotcom/microplastics-capstone/blob/main/6_comprehensive_evaluation/6.1_ml_vs_deep_learning_comparison/REPORT.md)

These results describe one fixed source-group partition. Repeated seeds measure variation in training on that partition. The test set has been examined in earlier experiments.

## Run locally

Open the notebooks on GitHub to review saved outputs. To rerun experiments, use Python 3.12 and Git LFS. The pinned PyTorch environment targets CUDA 13.0.

```bash
git lfs install
git clone https://github.com/kch-dotcom/microplastics-capstone.git
cd microplastics-capstone
python -m pip install -r requirements.txt
python -B test_dedup_protocol.py
```

Before running a notebook, check its first cells for project paths, required data, and execution mode. Overview notebooks open in review mode by default. Per-condition notebooks may launch training.
