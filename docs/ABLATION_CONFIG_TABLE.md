# 消融实验配置速查表

## 快速配置参考

### 所有实验配置

| ID | 实验名称 | DINOv3 | FGA | DWT | Laplace | HEMA | 命令示例 |
|----|----------|--------|-----|-----|---------|------|----------|
| 1 | `full_model` | ✓ | ✓ | ✓ | ✓ | ✓ | `bash scripts/quick_ablation.sh full_model True True True True True` |
| 2 | `no_fga` | ✓ | ✗ | ✓ | ✓ | ✓ | `bash scripts/quick_ablation.sh no_fga True False True True True` |
| 3 | `no_hema` | ✓ | ✓ | ✓ | ✓ | ✗ | `bash scripts/quick_ablation.sh no_hema True True True True False` |
| 4 | `dwt_only` | ✓ | ✓ | ✓ | ✗ | ✓ | `bash scripts/quick_ablation.sh dwt_only True True True False True` |
| 5 | `laplace_only` | ✓ | ✓ | ✗ | ✓ | ✓ | `bash scripts/quick_ablation.sh laplace_only True True False True True` |
| 6 | `dwt_only_no_hema` | ✓ | ✓ | ✓ | ✗ | ✗ | `bash scripts/quick_ablation.sh dwt_only_no_hema True True True False False` |
| 7 | `minimal` | ✓ | ✗ | ✓ | ✗ | ✗ | `bash scripts/quick_ablation.sh minimal True False True False False` |
| 8 | `no_dino` | ✗ | ✗ | ✓ | ✓ | ✓ | `bash scripts/quick_ablation.sh no_dino False False True True True` |

---

## 组件说明

### DINOv3分支
- **作用**: 提供预训练的视觉特征
- **实现**: ViT-Large骨干网络
- **参数**: `--use_dino True/False`

### FGA适配器
- **作用**: 特征门控适配器，用于高效微调DINOv3
- **实现**: 在Transformer块中插入可学习的门控层
- **参数**: `--use_dino_fga True/False`
- **依赖**: 需要 `use_dino=True`

### DWT高频提取
- **作用**: 提取离散小波变换的高频分量
- **实现**: 使用 `pytorch_wavelets` 库
- **参数**: `--use_dwt True/False`
- **注意**: 至少需要启用DWT或Laplace之一

### Laplace锐化
- **作用**: 使用Laplace算子提取边缘和细节特征
- **实现**: 卷积操作
- **参数**: `--use_laplace True/False`
- **注意**: 至少需要启用DWT或Laplace之一

### HEMA注意力
- **作用**: 高效混合注意力，增强空间特征表达
- **实现**: 高度和宽度方向的多尺度注意力
- **参数**: `--use_hema True/False`

---

## 实验目的对照表

| 研究问题 | 对比实验 | 关键发现 |
|---------|---------|----------|
| FGA是否有效？ | 实验1 vs 实验2 | 性能差异 = FGA的贡献 |
| HEMA是否必要？ | 实验1 vs 实验3 | 性能差异 = HEMA的贡献 |
| DWT vs Laplace？ | 实验4 vs 实验5 vs 实验1 | 哪种频域特征更优 |
| 融合是否必要？ | 实验1 vs (实验4 或 实验5) | 融合的增益 |
| DINOv3的贡献？ | 实验1 vs 实验8 | 语义特征的重要性 |
| 组件协同效应？ | 实验1, 6, 7 | 多组件协同增益 |

---

## 运行指南

### 1. 运行全部实验

```bash
cd /home/ganzhihua2010/DL_DINOv3Net
chmod +x scripts/ablation_study.sh
bash scripts/ablation_study.sh
```

### 2. 运行单个实验

```bash
# 示例：运行完整模型
bash scripts/quick_ablation.sh full_model True True True True True

# 示例：运行移除FGA实验
bash scripts/quick_ablation.sh no_fga True False True True True
```

### 3. 自定义实验

```bash
# 格式：脚本名 实验名 use_dino use_fga use_dwt use_laplace use_hema
bash scripts/quick_ablation.sh my_experiment True True False False True
```

### 4. 结果汇总

```bash
# 生成CSV和Markdown汇总表
python scripts/summarize_ablation_results.py --result_dir results/ablation_study

# 生成可视化图表
python scripts/visualize_ablation_results.py --result_dir results/ablation_study
```

---

## 预期实验时间

基于以下配置：
- 4 x GPU
- Batch size: 32
- Epochs: 10
- 训练数据: ForenSynths (~140k images)

**单个实验预计时间**: ~2-3小时

**全部8个实验预计时间**: ~16-24小时

---

## 结果文件结构

```
results/ablation_study/
├── full_model/
│   ├── checkpoint-best.pth
│   ├── log.txt
│   └── log_train.log
├── no_fga/
│   ├── checkpoint-best.pth
│   ├── log.txt
│   └── log_train.log
├── ... (其他实验目录)
├── ablation_summary.csv          # 汇总表格(CSV)
├── ablation_summary.md           # 汇总表格(Markdown)
├── ablation_configs.txt          # 实验配置记录
└── visualizations/               # 可视化图表
    ├── accuracy_comparison.png
    ├── component_contribution.png
    ├── feature_extraction_comparison.png
    └── configuration_heatmap.png
```

---

## 故障排除

### Q1: 参数组合非法

**错误**: `assert use_dwt or use_laplace`

**原因**: DWT和Laplace不能同时禁用

**解决**: 确保至少启用一个频域特征提取方法

---

### Q2: FGA参数冲突

**错误**: FGA相关错误

**原因**: `use_dino=False` 但 `use_fga=True`

**解决**: 如果禁用DINOv3，必须同时禁用FGA

---

### Q3: 内存不足

**错误**: CUDA out of memory

**解决方案**:
1. 减小batch size: `BATCH_SIZE=16`
2. 减少GPU数量: `GPU_NUM=2`
3. 使用梯度累积: `--update_freq 2`

---

## 数据收集清单

每个实验需要记录的关键指标：

- [ ] 最佳验证准确率
- [ ] 最佳验证损失
- [ ] 平均测试准确率
- [ ] 平均测试AP
- [ ] 模型参数量
- [ ] 训练时间
- [ ] GPU内存占用
- [ ] 收敛轮数

---

## 推荐实验顺序

1. **先运行基线** (实验1): 确保完整模型性能正常
2. **单组件消融** (实验2-5): 评估各组件独立贡献
3. **多组件消融** (实验6-7): 评估组件协同效应
4. **极端配置** (实验8): 评估分支重要性

---

## 论文写作建议

### 1. 消融实验表格

```
表X: 消融实验结果

| 配置 | DINOv3 | FGA | DWT | Laplace | HEMA | Acc(%) | AP(%) |
|------|--------|-----|-----|---------|------|--------|-------|
| 完整 |   ✓    |  ✓  |  ✓  |    ✓    |  ✓   | XX.XX  | XX.XX |
| -FGA |   ✓    |  ✗  |  ✓  |    ✓    |  ✓   | XX.XX  | XX.XX |
| ...  |   ...  | ... | ... |   ...   | ...  |  ...   |  ...  |
```

### 2. 组件贡献分析

"通过消融实验，我们发现：
- FGA适配器贡献了X.XX%的性能提升
- HEMA注意力模块贡献了X.XX%
- DWT和Laplace的融合比单独使用提升X.XX%
- DINOv3分支是最重要的组件，贡献了X.XX%"

### 3. 可视化图表

建议在论文中包含：
- 组件贡献柱状图
- 特征提取方法对比
- 配置-性能热力图

---

**最后更新**: 2025-10-22

