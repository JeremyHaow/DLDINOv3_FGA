# DLDINOv3_FGA 消融实验设计文档

## 概述

本文档详细说明了针对 DLDINOv3_FGA 网络设计的消融实验（Ablation Study），用于系统地评估网络中各个关键组件对最终性能的贡献。

## 网络架构概览

DLDINOv3_FGA 网络采用双分支架构，主要包含以下关键组件：

### 1. **频域融合分支 (Fusion Branch)**
   - **DWT高频提取器** (`DWTExtractor`): 使用离散小波变换提取图像高频分量
   - **Laplace锐化提取器** (`LaplaceExtractor`): 使用Laplace算子提取锐化特征
   - **HEMA注意力模块** (`HEMA`): 高效混合注意力机制，在高度和宽度方向应用注意力
   - **ResNet层**: 深度特征提取

### 2. **DINOv3分支 (DINO Branch)**
   - **ViT-Large骨干网络**: 预训练的DINOv3视觉Transformer
   - **FGA适配器** (`Feature-wise Gated Adapter`): 特征门控适配器，用于微调
   - **可选投影层**: 特征维度映射

### 3. **双分支分类器 (Dual-Branch Classifier)**
   - **特征融合**: 通道拼接（Concat）
   - **MLP分类器**: 多层感知机进行最终分类

## 消融实验设计

### 实验配置

我们设计了 **8个消融实验**，每个实验禁用一个或多个关键组件，以评估其贡献：

| 实验ID | 实验名称 | DINOv3 | FGA | DWT | Laplace | HEMA | 描述 |
|--------|---------|--------|-----|-----|---------|------|------|
| 1 | `full_model` | ✓ | ✓ | ✓ | ✓ | ✓ | **完整模型** - 所有组件启用（基线） |
| 2 | `no_fga` | ✓ | ✗ | ✓ | ✓ | ✓ | 移除FGA适配器 |
| 3 | `no_hema` | ✓ | ✓ | ✓ | ✓ | ✗ | 移除HEMA注意力模块 |
| 4 | `dwt_only` | ✓ | ✓ | ✓ | ✗ | ✓ | 只使用DWT（移除Laplace） |
| 5 | `laplace_only` | ✓ | ✓ | ✗ | ✓ | ✓ | 只使用Laplace（移除DWT） |
| 6 | `dwt_only_no_hema` | ✓ | ✓ | ✓ | ✗ | ✗ | DWT特征 + 无HEMA |
| 7 | `minimal` | ✓ | ✗ | ✓ | ✗ | ✗ | 最小配置 |
| 8 | `no_dino` | ✗ | ✗ | ✓ | ✓ | ✓ | 移除DINOv3分支 |

### 实验目的

1. **评估FGA适配器的作用** (实验2 vs 实验1)
   - FGA是否能有效提升DINOv3的微调效果？
   
2. **评估HEMA注意力模块的贡献** (实验3 vs 实验1)
   - HEMA注意力是否显著提升频域特征的表达能力？
   
3. **比较DWT vs Laplace** (实验4 vs 实验5 vs 实验1)
   - 哪种频域特征提取方式更有效？
   - 两者融合是否优于单独使用？
   
4. **评估DINOv3分支的重要性** (实验8 vs 实验1)
   - 仅使用频域特征能达到什么性能？
   - DINOv3分支贡献了多少性能提升？
   
5. **组合效应分析** (实验6, 7)
   - 多个组件同时移除时的性能变化
   - 识别组件间的协同效应

## 使用方法

### 1. 运行完整消融实验

```bash
cd /home/ganzhihua2010/DL_DINOv3Net
chmod +x scripts/ablation_study.sh
bash scripts/ablation_study.sh
```

该脚本会自动运行所有8个消融实验，每个实验的结果保存在 `results/ablation_study/<实验名称>/` 目录下。

### 2. 运行单个消融实验

如果只想运行特定的消融实验，可以使用以下命令模板：

```bash
# 示例：运行"移除FGA"实验
torchrun --nproc_per_node=4 main_finetune.py \
    --model DLDINOv3_FGA_Ablation \
    --use_dino True \
    --use_dino_fga False \
    --use_dwt True \
    --use_laplace True \
    --use_hema True \
    --data_path <训练数据路径> \
    --eval_data_path <评估数据路径> \
    --output_dir results/ablation_study/no_fga \
    --batch_size 32 \
    --epochs 10 \
    --blr 1e-3 \
    --use_swanlab \
    --project_name "DLDINOv3_Ablation_Study" \
    --run_name "no_fga_experiment"
```

### 3. 参数说明

- `--use_dino`: 是否使用DINOv3分支 (True/False)
- `--use_dino_fga`: 是否使用FGA适配器 (True/False)
- `--use_dwt`: 是否使用DWT特征提取 (True/False)
- `--use_laplace`: 是否使用Laplace特征提取 (True/False)
- `--use_hema`: 是否使用HEMA注意力模块 (True/False)

### 4. 结果汇总

实验完成后，使用以下命令生成结果汇总：

```bash
python scripts/summarize_ablation_results.py \
    --result_dir results/ablation_study
```

这将生成：
- `ablation_summary.csv`: CSV格式的结果表格
- `ablation_summary.md`: Markdown格式的结果表格
- 控制台输出：包含组件贡献分析

## 评估指标

每个实验记录以下关键指标：

1. **训练指标**
   - 最佳验证准确率 (Best Validation Accuracy)
   - 最佳验证损失 (Best Validation Loss)

2. **测试指标**
   - 平均测试准确率 (Mean Test Accuracy)
   - 平均测试AP (Mean Test Average Precision)

3. **模型复杂度**
   - 参数量 (Number of Parameters, in millions)

## 预期结果分析

### 1. 性能排序预期
```
完整模型 > 移除单个组件 > 移除多个组件 > 最小配置
```

### 2. 关键发现

通过消融实验，我们期望回答：

- **Q1**: FGA适配器相比冻结ViT能提升多少性能？
  - 对比实验1 vs 实验2
  
- **Q2**: HEMA注意力的贡献有多大？
  - 对比实验1 vs 实验3
  
- **Q3**: DWT和Laplace哪个更重要？
  - 对比实验4, 5, 1
  
- **Q4**: DINOv3分支的性能增益？
  - 对比实验1 vs 实验8
  
- **Q5**: 是否存在组件间的协同效应？
  - 观察 (实验1 - 实验2) + (实验1 - 实验3) 是否等于 (实验1 - 实验6)

## 结果可视化

建议绘制以下图表：

1. **柱状图**: 各实验的测试准确率对比
2. **雷达图**: 不同实验在多个数据集上的性能
3. **折线图**: 训练过程中的损失和准确率曲线
4. **贡献分析图**: 每个组件对性能的贡献百分比

## 文件结构

```
DL_DINOv3Net/
├── models/
│   └── DLDINOv3_FGA_Ablation.py    # 支持消融实验的模型定义
├── scripts/
│   ├── ablation_study.sh            # 消融实验运行脚本
│   └── summarize_ablation_results.py # 结果汇总脚本
├── docs/
│   └── ABLATION_STUDY.md            # 本文档
└── results/
    └── ablation_study/              # 实验结果目录
        ├── full_model/              # 完整模型结果
        ├── no_fga/                  # 移除FGA结果
        ├── no_hema/                 # 移除HEMA结果
        ├── dwt_only/                # 仅DWT结果
        ├── laplace_only/            # 仅Laplace结果
        ├── dwt_only_no_hema/        # DWT+无HEMA结果
        ├── minimal/                 # 最小配置结果
        ├── no_dino/                 # 无DINOv3结果
        ├── ablation_summary.csv     # 结果汇总(CSV)
        └── ablation_summary.md      # 结果汇总(Markdown)
```

## 实验建议

1. **确保公平性**: 所有实验使用相同的：
   - 训练数据和评估数据
   - 随机种子 (--seed 42)
   - 超参数配置
   - 训练轮数

2. **多次运行**: 对于关键实验，建议运行3-5次取平均值，以减少随机性影响

3. **充分训练**: 确保每个实验都训练到收敛

4. **记录细节**: 保存完整的训练日志和配置文件

## 故障排除

### 问题1: 某些实验运行失败

**解决方案**: 检查参数组合是否合法
- `use_dwt` 和 `use_laplace` 不能同时为 False
- 如果 `use_dino` 为 False，则 `use_dino_fga` 必须为 False

### 问题2: 内存不足

**解决方案**: 
- 减小 batch_size
- 使用梯度累积
- 减少GPU数量

### 问题3: 结果汇总脚本找不到数据

**解决方案**:
- 确保实验已完成并生成了 `log.txt` 文件
- 检查 `--result_dir` 路径是否正确

## 引用与参考

如果使用本消融实验框架，请引用：

```bibtex
@article{your_paper,
  title={DLDINOv3: Deep Learning with DINOv3 for AI-Generated Image Detection},
  author={Your Name},
  journal={Your Conference/Journal},
  year={2025}
}
```

## 联系方式

如有问题，请联系：ganzhihua2010

---

**最后更新**: 2025-10-22

