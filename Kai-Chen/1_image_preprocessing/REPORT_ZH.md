# 原图去重与插值方法选择

当前第一阶段采用：**去重原图 → RGB → 边缘中位色填充为正方形 → Bilinear缩放至224×224。**

## 原图去重

原始4795个文件中，695组Hard图像各有两份完全相同的文件。按原始文件SHA-256去重，解码RGB像素哈希交叉核验，保留4100张不同内容的图像。每组按路径排序保留第一份。原始发布文件保留在raw目录，当前使用deduplicated目录。验证集和测试集未发现完全重复图像；原有来源分组划分保持不变。不同内容不代表颗粒或采集来源相互独立。

| 集合 | Hard | Line | Pellet | Foam | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1746 | 477 | 317 | 114 | 2654 |
| validation | 472 | 88 | 76 | 38 | 674 |
| test | 574 | 94 | 76 | 28 | 772 |

数据契约：[完整去重清单](1.3_image_dataset/deduplication/dataset_manifest.csv)、[重复项与保留项映射](1.3_image_dataset/deduplication/duplicates.csv)、[原始文件盘点](1.3_image_dataset/deduplication/original_inventory.csv)。

## 七种插值方法比较

复用并重新核验已有的7方法×3随机种子共21次完成实验。每次实验的训练2654张、验证674张清单，与当前原图去重清单逐行一致；原图哈希、保存文件校验和、初始权重配对、固定训练配置、最佳epoch和逐图验证预测均已核对。没有重新训练，也没有把旧的未去重训练结果标成新结果。

比较使用ResNet-18 ImageNet权重、种子42/43/44、batch32；冻结骨干5个epoch（lr0.001），全网微调10个epoch（lr0.0001），加权损失使用去重后的训练计数；仅训练图像随机水平/垂直翻转。冻结阶段骨干统计量固定，原图验证Macro-F1选权重。Hamming、Cubic B-spline和Mitchell-Netravali使用初筛notebook记录的自定义核实现，图像预览也使用这些相同实现。

| 方法 | 验证Macro-F1均值 ± 样本标准差 | 历史预处理耗时 ms/图 |
| --- | ---: | ---: |
| Lanczos | 0.8942 ± 0.0187 | 0.764 |
| Bicubic | 0.8938 ± 0.0328 | 0.910 |
| Bilinear | 0.8881 ± 0.0073 | 0.705 |
| Cubic_B-spline | 0.8839 ± 0.0297 | 8.302 |
| Nearest | 0.8830 ± 0.0116 | 0.506 |
| Hamming | 0.8735 ± 0.0172 | 9.263 |
| Mitchell-Netravali | 0.8674 ± 0.0145 | 9.892 |

耗时为各种子记录的预处理测量中位数；每次测量使用相同256张图、预热5次、重复3轮，包含打开/解码、RGB、填充和缩放。操作系统缓存未控制，小幅耗时差不代表统计显著性。

## 确认使用Bilinear

Lanczos的验证均值最高。Bilinear落后0.006054（约0.605个百分点），位于项目原有0.01 Macro-F1实用容差内。Bilinear的样本标准差在本次七方法比较中最小，记录耗时也低于另两个入围方法Lanczos和Bicubic。结合用户明确指定的后续统一输入，选择Bilinear作为工程方案。该决定不声称Bilinear分数第一，也不证明方法统计等效；Lanczos和Bicubic保留为对照。

第一阶段比较没有读取模型测试指标。测试集只为全数据去重和文件完整性而盘点，不用于选择插值方案。已有测试集曾在后续历史实验中使用，本次不会使其重新成为未接触的最终独立测试集。

[21次实验明细](1.2_initial_screening/verified_comparison/experiment_log.csv) · [完整比较表](1.2_initial_screening/verified_comparison/comparison.csv) · [选择记录](selection.json) · [比较图](1.2_initial_screening/verified_comparison/comparison.png)

## 当前数据入口

后续阶段应使用 `1.3_image_dataset/Bilinear_deduplicated/` 和 `1.3_image_dataset/deduplication/dataset_manifest.csv`。当前有4100张RGB、224×224图像，文件名与清单path列对应。不要重新从历史Bilinear目录推断数据划分。

`original_data/raw/`、原来的 `Bilinear/`、原来的插值预览和各历史runs保留作追溯；它们不代表本次去重数据入口。第二至第五阶段已完成独立的去重重跑；旧实验继续保留为历史数据口径。迁移说明见 ../deduplication_revision/MIGRATION_ZH.md。

## 图片预览

以下每类10张图均从去重后的训练集抽取，相同原图用于全部七种方法；完整路径在[样本清单](1.1_interpolation_comparison/deduplicated_comparison/selected_samples.csv)。显示缩略图不改变保存的模型输入。

![Hard](1.1_interpolation_comparison/deduplicated_comparison/hard.png)

![Line](1.1_interpolation_comparison/deduplicated_comparison/line.png)

![Pellet](1.1_interpolation_comparison/deduplicated_comparison/pellet.png)

![Foam](1.1_interpolation_comparison/deduplicated_comparison/foam.png)
