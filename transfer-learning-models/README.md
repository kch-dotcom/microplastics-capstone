# **Microplastic Image Classification Using Transfer Learning**

## **Project Overview**

This project investigates the use of deep learning and transfer learning to classify microplastic images into four morphology-based categories:

* Foam  
* Hard  
* Line  
* Pellet

Three pretrained deep learning models are evaluated:

* ResNet-18  
* EfficientNet-B0  
* MobileViT-Small

The goal is to compare the performance of different pretrained architectures on a relatively small and imbalanced microplastic image dataset.

---

## **Project Structure**

```
microplastic-classification/
│
├── preprocessing/
│   └── bilinear_upsampling.ipynb
│
├── models/
│   ├── ResNet18/
│   │   └── ResNet18_Transfer_Learning.ipynb
│   │
│   ├── EfficientNetB0/
│   │   └── EfficientNet_B0_Transfer_Learning.ipynb
│   │
│   └── MobileViT/
│       └── MobileViT_Small_Transfer_Learning.ipynb
│
├── dataset_split.csv
│
└── README.md
```

The image dataset is stored separately in Google Drive and is accessed by the notebooks during training.

---

# **Preprocessing**

## **Upsampling**

The original microplastic images were processed using different upsampling methods. After comparing the methods, bilinear interpolation was selected as the preprocessing method for the modeling stage.

Bilinear interpolation was then applied consistently to the image dataset.

The resulting images are stored in the following class folders:

```
bilinear_244x244/
├── foam/
├── hard/
├── line/
└── pellet/
```

The processed images are used as the input dataset for all three models.

---

# **Dataset**

## **Classes**

The dataset contains four microplastic morphology classes:

| Class | Description |
| ----- | ----- |
| Foam | Foam-shaped microplastics |
| Hard | Hard-shaped microplastics |
| Line | Line-shaped microplastics |
| Pellet | Pellet-shaped microplastics |

## **Dataset Split**

The dataset was divided into three groups:

* Training  
* Validation  
* Testing

A group-based split was used so that images belonging to the same capture group remain in the same dataset split. This helps reduce the possibility of related or near-duplicate images appearing in both training and testing data.

The same dataset split is used for all three models.

### **Dataset Counts**

| Split | Foam | Hard | Line | Pellet | Total |
| ----- | ----- | ----- | ----- | ----- | ----- |
| Training | 120 | 2,597 | 438 | 350 | 3,505 |
| Validation | 23 | 417 | 81 | 66 | 587 |
| Testing | 39 | 473 | 140 | 53 | 705 |

Total images: **4,797**

---

# **Modeling**

All three models use pretrained ImageNet weights and transfer learning.

Because the dataset is imbalanced, class-weighted cross-entropy loss is used during training. The class weights are calculated using the training set.

The models are trained using Google Colab with Google Drive mounted.

General training settings include:

* Batch size: 32  
* Epochs: 15  
* Learning rate: 0.001  
* Optimizer: Adam  
* Loss: Weighted Cross-Entropy Loss

The best model checkpoint is selected based on validation Macro F1.

---

# **ResNet-18**

ResNet-18 is used as one of the transfer learning architectures.

The model uses pretrained ImageNet weights. The pretrained layers are frozen, and the final fully connected classification layer is replaced with a new layer containing four outputs corresponding to the four microplastic classes.

### **ResNet-18 Methodology**

* Pretrained ImageNet weights  
* Pretrained layers frozen  
* Final fully connected layer replaced  
* Four output classes  
* Input size: 224 × 224  
* Random horizontal flipping used during training  
* Random rotation used during training  
* ImageNet normalization applied  
* Weighted cross-entropy loss  
* Adam optimizer  
* Learning rate: 0.001  
* 15 training epochs  
* Best model selected using validation Macro F1

---

# **EfficientNet-B0**

EfficientNet-B0 is used as a second transfer learning architecture.

The model uses pretrained ImageNet weights. The pretrained feature extraction layers are frozen, while the final classifier is replaced with a four-class classification layer.

The notebook uses 224 × 224 input images and ImageNet normalization.

### **EfficientNet-B0 Methodology**

* Pretrained ImageNet weights  
* Feature extraction layers frozen  
* Final classifier replaced  
* Four output classes  
* Input size: 224 × 224  
* Random horizontal flipping used during training  
* Random rotation used during training  
* ImageNet normalization applied  
* Weighted cross-entropy loss  
* Adam optimizer  
* Learning rate: 0.001  
* 15 training epochs  
* Best model selected using validation Macro F1

The EfficientNet-B0 notebook trains only the new classifier while keeping the pretrained feature extractor frozen.

---

# **MobileViT-Small**

MobileViT-Small is used as the third transfer learning architecture.

The model uses pretrained ImageNet weights. All pretrained parameters are frozen, while the classification head is trained for the four microplastic classes.

The MobileViT-Small notebook uses 256 × 256 input images with random horizontal flipping and random rotation during training.

### **MobileViT-Small Methodology**

* Pretrained ImageNet weights  
* Pretrained model parameters frozen  
* Classification head trained  
* Four output classes  
* Input size: 256 × 256  
* Random horizontal flipping used during training  
* Random rotation used during training  
* Weighted cross-entropy loss  
* Adam optimizer  
* Learning rate: 0.001  
* 15 training epochs  
* Best model selected using validation Macro F1

---

# **Data Augmentation**

Training images use two basic augmentation techniques:

* Random horizontal flipping  
* Random rotation up to 10 degrees

Validation and testing images are not randomly augmented.

These transformations are applied during model training rather than permanently changing the stored dataset.

---

# **Handling Class Imbalance**

The dataset contains substantially more `hard` images than the other classes.

To reduce the effect of this imbalance, class weights are calculated from the training set and supplied to the cross-entropy loss function.

The weights used in the models are:

| Class | Weight |
| ----- | ----- |
| Foam | 7.3021 |
| Hard | 0.3374 |
| Line | 2.0006 |
| Pellet | 2.5036 |

This gives greater importance to classes with fewer training examples.

---

# **Evaluation**

The models are evaluated using:

* Accuracy  
* Precision  
* Recall  
* F1-score  
* Macro F1  
* Confusion matrix

## **Macro F1**

Macro F1 is used as the primary metric for selecting the best model.

Macro F1 calculates the F1-score for each class and gives each class equal importance. This is useful for this dataset because the number of images differs substantially between classes.

The validation set is used to determine the best model checkpoint.

The test set is reserved for final model evaluation.

---

# **Data Leakage Prevention**

Data leakage is addressed through the group-based dataset split.

Images from the same capture group are kept within the same split rather than being distributed between training, validation, and testing.

This prevents the model from potentially training on an image and then being tested on another closely related image from the same capture group.

The same `dataset_split.csv` file is used across the three models so that the models are evaluated on the same data.

---

# **Software and Environment**

The project was developed using:

* Google Colab  
* Google Drive  
* Python  
* PyTorch  
* Torchvision  
* timm  
* scikit-learn  
* NumPy  
* Pandas  
* Matplotlib  
* Pillow

Google Drive is mounted in Google Colab to access the processed images and dataset split.

---

# **Model Comparison**

The three architectures are trained and evaluated using the same dataset split and general transfer learning methodology.

| Model | Pretrained | Frozen Feature Extractor | Input Size |
| ----- | ----- | ----- | ----- |
| ResNet-18 | ImageNet | Yes | 224 × 224 |
| EfficientNet-B0 | ImageNet | Yes | 224 × 224 |
| MobileViT-Small | ImageNet | Yes | 256 × 256 |

The models can then be compared using their test-set accuracy, precision, recall, F1-score, Macro F1, and confusion matrices.

---

# **Reproducibility**

To reproduce the experiments:

1. Open the appropriate Jupyter notebook in Google Colab.  
2. Mount Google Drive.  
3. Make sure the bilinear-upsampled dataset is available in the expected Google Drive location.  
4. Make sure `dataset_split.csv` is available.  
5. Enable a GPU runtime in Google Colab.  
6. Run the notebook cells in order.  
7. The best model is saved based on validation Macro F1.  
8. The final test metrics and confusion matrix are generated after loading the best model.

---

# **Authors**

Microplastic Image Classification Research Project

Developed using Google Colab, Python, and PyTorch.

