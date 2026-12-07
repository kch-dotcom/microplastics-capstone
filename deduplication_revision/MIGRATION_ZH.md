# 去重实验迁移完成说明

第一阶段完整核验通过，复用了 21 次已去重的插值实验；第二至第五阶段的 345 次正式训练全部完成并通过验收。历史数据、模型和运行目录保留在原位置；被替换的入口代码、notebook 和报告在迁移归档中保存了逐字节备份。

原始 4,795 个文件去除 695 份完全重复的 Hard 训练图片，得到 4,100 张不同内容图像。训练 2,654 张（Hard 1,746、Line 477、Pellet 317、Foam 114），验证 674 张，测试 772 张。沿用原来源分组划分。本次没有发现这些完全重复图片跨集合泄漏，也未据此证明所有颗粒或采集来源相互独立。

所有阶段读取同一去重清单和内容指纹；224 输入使用 Bilinear_deduplicated，320 输入从同一去重原图直接生成。类别权重、采样目标、增强数量和更新预算均已重算。5.1 的等步数对照为 3,285 次更新、每 219 次更新验证。5.2/5.3 的六个比例为 266、530、796、1,328、1,992、2,654 张训练原图；先取嵌套子集，再应用训练增强。

验证集选择模型和方案，锁定权重哈希及验证选择后才生成测试预测。每次完整验证为 674 条、测试为 772 条，每图一次，不使用 TTA。逐图概率、类别指标、混淆矩阵、训练历史、输入清单和代码快照均保存在各运行目录。冒烟、失败及未完成任务不计入正式验收。

第三阶段仍使用原四种模型/训练组合，第四和第五阶段保留 EfficientNet-B0 专项设计；这些专项结果不能直接声称是重选后的全局最优。去重同时改变类别比例、每轮条目和更新次数，新旧分数变化不能仅解释为消除了信息泄漏。冻结特征缓存的分类层计时不能直接与历史完整前向计时求速度比。

三个种子反映一次固定划分上的训练波动。现有测试集此前已被使用，仍为既有测试集，不是新的未接触独立测试集。

- 第 2 阶段：[新报告](../2_method_exploration/runs/dedup_20261121_v1/REPORT.md)；[新旧对照](../2_method_exploration/runs/dedup_20261121_v1/old_vs_new.csv)。
- 第 3 阶段：[新报告](../3_class_imbalance_handling/runs/dedup_20261121_v1/REPORT.md)；[新旧对照](../3_class_imbalance_handling/runs/dedup_20261121_v1/old_vs_new.csv)。
- 第 4 阶段：[新报告](../4_input_resolution_comparison/runs/dedup_20261121_v1/REPORT.md)；[新旧对照](../4_input_resolution_comparison/runs/dedup_20261121_v1/old_vs_new.csv)。
- 第 5.1 阶段：[新报告](../5_augmentation_strategy_and_data_efficiency/5.1_augmentation_strategy_comparison/runs/dedup_20261121_v1_20261122T010700043858Z/REPORT.md)；[新旧对照](../5_augmentation_strategy_and_data_efficiency/5.1_augmentation_strategy_comparison/runs/dedup_20261121_v1_20261122T010700043858Z/old_vs_new.csv)。
- 第 5.2 阶段：[新报告](../5_augmentation_strategy_and_data_efficiency/5.2_data_efficiency_experiment/runs/dedup_20261121_v1_20261122T011234726202Z/REPORT.md)；[新旧对照](../5_augmentation_strategy_and_data_efficiency/5.2_data_efficiency_experiment/runs/dedup_20261121_v1_20261122T011234726202Z/old_vs_new.csv)。
- 第 5.3 阶段：[新报告](../5_augmentation_strategy_and_data_efficiency/5.3_fine_tuning_comparison/runs/dedup_20261121_v1_20261122T012316900340Z/REPORT.md)；[新旧对照](../5_augmentation_strategy_and_data_efficiency/5.3_fine_tuning_comparison/runs/dedup_20261121_v1_20261122T012316900340Z/old_vs_new.csv)。

逐实验状态见 [completion.csv](completion.csv)，逐阶段验收见 [accepted_stages.csv](accepted_stages.csv)，总体验收见 [acceptance.json](acceptance.json)。

复核命令：`python test_dedup_protocol.py`；第二至第四阶段可用 `python dedup_workflow.py --check FULL_RUN_DIRECTORY`；第五阶段保留各 runner 的 `--check` 接口。原 notebook 入口改为调用完整阶段矩阵，以保证锁定阶段选择后再测试；原始 notebook 及输出见迁移归档。



## 新一轮实验结论


以下排名和策略选择均依据验证集；测试指标只作锁定选择后的描述。均值±样本标准差来自三个训练种子，不代表独立数据划分的不确定性。

- 第 2 阶段，本阶段保留矩阵中验证均值最高的是 **MobileViT-Small / Freeze_then_Fine-tune**：验证 Macro-F1 **0.8926 ± 0.0201**；测试 **0.8586 ± 0.0238**。

- 第 3 阶段，本阶段保留矩阵中验证均值最高的是 **EfficientNet-B0 / Freeze_then_Fine-tune / No_weighting_alpha_0**：验证 Macro-F1 **0.9397 ± 0.0044**；测试 **0.8923 ± 0.0375**。

- 第 4 阶段，本阶段保留矩阵中验证均值最高的是 **EfficientNet-B0 / Freeze / 320×320**：验证 Macro-F1 **0.9518 ± 0.0010**；测试 **0.9190 ± 0.0012**。

- 第 5.1 阶段按既定 0.005 验证均值容差规则选择 **U1**；增强候选中验证均值最高的是 **U2**。选定策略的测试 Macro-F1 为 **0.9136 ± 0.0023**。

- 第 5.2 阶段，各训练比例选定的 Freeze 策略为：10%：U2；20%：U1；30%：U1；50%：U1；75%：U1；100%：U1。

- 第 5.3 阶段的 30 个同数据比例、同策略配对条件中，Fine-tune 的验证均值较高有 **15** 个，Freeze 较高有 **15** 个，数值相同有 **0** 个。共享数据的这些条件并非独立试验；该比较同时包含学习率和骨干训练模式的差异。

第三阶段继续使用原来的四个候选组合；第四、第五阶段仍为固定 EfficientNet-B0 设计。以上阶段排名不能拼接成未经验证的全局最优方案。


## 新旧预处理版本的额外发现


保留下来的 4,100 张图片在旧 Bilinear 导出与当前去重 Bilinear 输入之间全部存在 RGB 像素差异。历史分辨率实验在 2026-11-03 的 source_manifest.csv 和报告中已经记录过这些差异；当前输入与该历史实验直接从原图重建的 224、320 输入逐图一致。这不是本次迁移新引入的图片损坏。

因此第二、第三、第五阶段的新旧对照同时包含去重及预处理输入版本的变化，不能把分数差异单独归因于删除重复副本。第四阶段的新旧分辨率实验使用相同的原图重建预处理。旧导出目录的具体生成实现尚未完全追溯；名义上都称 Bilinear 不足以证明像素一致。当前批次继续使用第一阶段已经核验通过的统一输入。

[逐图像素审计](legacy_input_pixel_audit.csv) · [审计结论](legacy_input_pixel_audit.json)


## 去重后的增强条目分布


| 策略 | Hard | Line | Pellet | Foam | 总条目/轮 |
|---|---:|---:|---:|---:|---:|
| U1 | 1746 | 477 | 317 | 114 | 2654 |
| U2 | 1746 | 954 | 634 | 228 | 3562 |
| U3 | 1746 | 1431 | 951 | 342 | 4470 |
| U4 | 1746 | 1908 | 1268 | 456 | 5378 |
| U5 | 1746 | 2385 | 1585 | 570 | 6286 |
| B | 1746 | 1746 | 1746 | 1746 | 6984 |

Hard 原图去重后为 1,746 张；沿用原增强比例时，U4、U5 的 Line 条目分别达到 1,908、2,385，超过 Hard。因此它们不再保持 Hard 条目最多的分布。这是保留原实验矩阵后的实际变化，需与训练原图数、更新次数一起解释。增强视图不是新增的独立原图。

[逐实验上游来源](upstream_provenance.csv) · [软件环境](environment.json) · [最终输入核验](final_input_audit.json)
