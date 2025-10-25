# FGA参数消融实验设计

## 📋 实验目标

系统地研究**FGA模块数量 (`fga_count`)** 和 **瓶颈层缩减因子 (`fga_reduction_factor`)** 对模型性能的影响。

---

## 🔧 实验参数

### **固定参数**
- **`fga_dropout_prob = 0.1`** - FGA的Dropout概率（轻量级Adapter推荐值）

### **1. `fga_count` - FGA模块数量**

控制在24个ViT blocks中创建多少个FGA模块（共享模式）。

| fga_count | 共享粒度 | 每个FGA负责blocks数 | 特点 |
|-----------|----------|---------------------|------|
| 4 | 粗粒度 | 6个blocks | 参数少，共享多 |
| 8 | 中粒度 | 3个blocks | 平衡 |
| 12 | 细粒度 | 2个blocks | 参数多，更精细 |

**说明**: 
- 24个blocks均匀分配给N个FGA模块
- 例如 `count=4`：blocks 0-5共享FGA_0，blocks 6-11共享FGA_1，等等

---

### **2. `fga_reduction_factor` - 瓶颈层缩减因子**

控制单个FGA的MLP容量。

| reduction | bottleneck维度 | 单个FGA参数量 | 特点 |
|-----------|----------------|---------------|------|
| 2 | 512 | 2.10M | 大容量，强表达 |
| 4 | 256 | 1.05M | 中容量，平衡 |
| 8 | 128 | 0.52M | 小容量，轻量 |

**计算公式**:
```
bottleneck_dim = embed_dim / reduction_factor
               = 1024 / reduction_factor

单个FGA参数量 = 2 × embed_dim × bottleneck_dim
              = 2 × 1024 × bottleneck_dim
```

---

## 🔬 实验矩阵

总共 **9个实验配置** (3×3)：

| 实验名称 | Count | Reduction | Blocks/FGA | Bottleneck | FGA参数量 | 描述 |
|----------|-------|-----------|------------|------------|-----------|------|
| **fga_c4_r2** | 4 | 2 | 6 | 512 | 8.4M | 粗共享+大容量 |
| **fga_c4_r4** | 4 | 4 | 6 | 256 | 4.2M | 粗共享+中容量 |
| **fga_c4_r8** | 4 | 8 | 6 | 128 | 2.1M | 粗共享+小容量 |
| **fga_c8_r2** | 8 | 2 | 3 | 512 | 16.8M | 中共享+大容量 |
| **fga_c8_r4** | 8 | 4 | 3 | 256 | 8.4M | 中共享+中容量 |
| **fga_c8_r8** | 8 | 8 | 3 | 128 | 4.2M | 中共享+小容量 |
| **fga_c12_r2** | 12 | 2 | 2 | 512 | 25.2M | 细共享+大容量 |
| **fga_c12_r4** | 12 | 4 | 2 | 256 | 12.6M | 细共享+中容量 |
| **fga_c12_r8** | 12 | 8 | 2 | 128 | 6.3M | 细共享+小容量 |

---

## 📊 分析维度

### **1. Count影响分析 (固定Reduction)**

验证共享粒度对性能的影响：

```
固定Reduction=4：
  Count=4  (6块/FGA, 4.2M)  vs
  Count=8  (3块/FGA, 8.4M)  vs
  Count=12 (2块/FGA, 12.6M)

问题: 更细粒度的共享是否带来性能提升？
```

### **2. Reduction影响分析 (固定Count)**

验证FGA容量对性能的影响：

```
固定Count=8：
  Reduction=2 (Bottleneck=512, 16.8M) vs
  Reduction=4 (Bottleneck=256, 8.4M)  vs
  Reduction=8 (Bottleneck=128, 4.2M)

问题: 更大的bottleneck是否提升表达能力？
```

### **3. 参数效率分析**

在相似参数量下，对比不同配置：

```
~4M参数级别:
  fga_c4_r4 (4.2M)  vs  fga_c8_r8 (4.2M)
  → 少FGA+中容量 vs 多FGA+小容量

~8M参数级别:
  fga_c4_r2 (8.4M)  vs  fga_c8_r4 (8.4M)
  → 少FGA+大容量 vs 多FGA+中容量

问题: 容量重要还是共享粒度重要？
```

### **4. 性价比分析**

```
准确率 / 参数量 = 性价比

找出最佳平衡点：
  - 哪个配置在参数量最少的情况下达到最高准确率？
  - 参数量增加带来的边际收益是多少？
```

---

## 🚀 使用方法

### **1. 运行消融实验**

```bash
cd /home/ganzhihua2010/DL_DINOv3Net

# 运行全部9个实验
bash scripts/ablation_fga_params.sh

# 或运行单个实验 (手动指定参数)
bash scripts/ablation_fga_params.sh fga_c8_r4  # 示例
```

**注意**: 
- 全部实验预计需要 **9 × 训练时间**
- 建议在充足的计算资源下运行
- 可以修改脚本中的 `EPOCHS` 减少训练轮数用于快速测试

---

### **2. 查看实验结果**

```bash
# 自动汇总所有实验结果
python scripts/summarize_fga_ablation.py --result_dir results/fga_params_ablation

# 查看汇总CSV
cat results/fga_params_ablation/fga_params_summary.csv

# 查看单个实验log
tail -f results/fga_params_ablation/fga_c4_r4/log_train.log
```

---

### **3. 结果分析**

汇总脚本会自动生成以下分析：

1. **完整结果表格**
   - 所有实验的准确率、参数量、最佳epoch

2. **最佳准确率配置**
   - Top 3 准确率配置及其参数设置

3. **Count影响分析**
   - 固定Reduction，对比不同Count的性能

4. **Reduction影响分析**
   - 固定Count，对比不同Reduction的性能

5. **参数效率排名**
   - 按 准确率/参数量 排序

---

## 📈 预期结果假设

### **可能的发现**:

1. **Count的Sweet Spot**
   - 过少 (4): 共享粒度太粗，可能不够精细
   - 适中 (8): 平衡共享与精细度
   - 过多 (12): 参数多但收益递减

2. **Reduction的Trade-off**
   - Reduction=2: 容量大但可能过拟合
   - Reduction=4: 平衡点 ⭐
   - Reduction=8: 轻量但可能表达不足

3. **参数效率**
   - 预期 `fga_c8_r4` 或 `fga_c4_r4` 是最佳平衡
   - 高参数配置 (c12_r2) 可能过拟合

---

## 🔍 如何解读结果

### **指标说明**:

| 指标 | 说明 |
|------|------|
| **Best Acc** | 所有epoch中的最高验证准确率 |
| **Best Epoch** | 达到最高准确率的epoch |
| **Final Acc** | 最后一个epoch的准确率 |
| **Total FGA (M)** | FGA模块的总参数量 |
| **Blocks/FGA** | 每个FGA负责的blocks数量 |

### **关键问题**:

1. ✅ **Count增加时准确率是否提升？**
   - 如果是 → 更细粒度的共享有效
   - 如果否 → 参数共享更高效

2. ✅ **Reduction减小（容量增大）时准确率是否提升？**
   - 如果是 → FGA需要更强的表达能力
   - 如果否 → 当前容量已充足

3. ✅ **哪个配置的参数效率最高？**
   - 指导后续模型设计和部署

4. ✅ **是否存在过拟合现象？**
   - 观察 Best Acc vs Final Acc 差距
   - 高参数配置更容易过拟合

---

## 💡 下一步行动

根据实验结果：

### **如果 Count=4 最优**:
→ 使用粗粒度共享，减少参数量

### **如果 Count=8 最优**:
→ 保持当前设计 (已是默认值)

### **如果 Count=12 最优**:
→ 更细粒度共享有效，但要权衡参数量

### **如果 Reduction=2 最优**:
→ FGA需要更大容量，增加bottleneck

### **如果 Reduction=4 最优**:
→ 保持当前设计 (已是推荐值)

### **如果 Reduction=8 最优**:
→ 可以使用更轻量的FGA，利于部署

---

## 📝 实验记录

| 日期 | 配置 | Best Acc | 备注 |
|------|------|----------|------|
| - | - | - | 待填充 |

---

## 🔗 相关文件

- **实验脚本**: `scripts/ablation_fga_params.sh`
- **汇总脚本**: `scripts/summarize_fga_ablation.py`
- **模型代码**: `models/DLDINOv3_FGA_Ablation.py`
- **训练代码**: `main_finetune.py`
- **结果目录**: `results/fga_params_ablation/`

---

**祝实验顺利！🎯**

