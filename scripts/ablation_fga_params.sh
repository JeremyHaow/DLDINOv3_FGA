#!/bin/bash

# FGA参数消融实验脚本
# 系统地测试fga_count和fga_reduction_factor的影响

GPU_NUM=4
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12791

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# 训练和评估数据集
TRAIN_DATASET="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"
EVAL_DATASET="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage_val"

# 基础参数配置
BATCH_SIZE=32
EPOCHS=5
LR=1e-3
WEIGHT_DECAY=0.01
WARMUP_EPOCHS=0
SEED=42
NUM_WORKERS=16

# DINOv3模型路径
DINOV3_PATH="pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# FGA参数消融实验配置列表
# 格式: "实验名称|fga_count|fga_reduction_factor|描述"
# count: 4, 8, 12
# reduction: 2, 4, 8
FGA_CONFIGS=(
    # Count=4 的三种reduction
    "fga_c4_r2|4|2|Count=4, Reduction=2 (每6块共享, 大容量)"
    "fga_c4_r4|4|4|Count=4, Reduction=4 (每6块共享, 中容量)"
    "fga_c4_r8|4|8|Count=4, Reduction=8 (每6块共享, 小容量)"
    
    # Count=8 的三种reduction
    "fga_c8_r2|8|2|Count=8, Reduction=2 (每3块共享, 大容量)"
    "fga_c8_r4|8|4|Count=8, Reduction=4 (每3块共享, 中容量)"
    "fga_c8_r8|8|8|Count=8, Reduction=8 (每3块共享, 小容量)"
    
    # Count=12 的三种reduction
    "fga_c12_r2|12|2|Count=12, Reduction=2 (每2块共享, 大容量)"
    "fga_c12_r4|12|4|Count=12, Reduction=4 (每2块共享, 中容量)"
    "fga_c12_r8|12|8|Count=12, Reduction=8 (每2块共享, 小容量)"
)

# 创建消融实验结果目录
ABLATION_ROOT="results/fga_params_ablation"
mkdir -p $ABLATION_ROOT

# 创建实验配置记录文件
CONFIG_LOG="${ABLATION_ROOT}/fga_params_configs.txt"
echo "FGA参数消融实验配置记录 - $(date)" > $CONFIG_LOG
echo "========================================" >> $CONFIG_LOG
echo "FGA Count: 4, 8, 12" >> $CONFIG_LOG
echo "FGA Reduction Factor: 2, 4, 8" >> $CONFIG_LOG
echo "Total: 9 experiments" >> $CONFIG_LOG
echo "========================================" >> $CONFIG_LOG
echo "" >> $CONFIG_LOG

# 打印参数量预估表
echo "========================================" | tee -a $CONFIG_LOG
echo "参数量预估 (单个FGA × Count):" | tee -a $CONFIG_LOG
echo "----------------------------------------" | tee -a $CONFIG_LOG
echo "Reduction=2: 2.10M × Count" | tee -a $CONFIG_LOG
echo "Reduction=4: 1.05M × Count" | tee -a $CONFIG_LOG
echo "Reduction=8: 0.52M × Count" | tee -a $CONFIG_LOG
echo "----------------------------------------" | tee -a $CONFIG_LOG
echo "Count=4,  Reduction=2: 8.4M 参数" | tee -a $CONFIG_LOG
echo "Count=4,  Reduction=4: 4.2M 参数" | tee -a $CONFIG_LOG
echo "Count=4,  Reduction=8: 2.1M 参数" | tee -a $CONFIG_LOG
echo "Count=8,  Reduction=2: 16.8M 参数" | tee -a $CONFIG_LOG
echo "Count=8,  Reduction=4: 8.4M 参数" | tee -a $CONFIG_LOG
echo "Count=8,  Reduction=8: 4.2M 参数" | tee -a $CONFIG_LOG
echo "Count=12, Reduction=2: 25.2M 参数" | tee -a $CONFIG_LOG
echo "Count=12, Reduction=4: 12.6M 参数" | tee -a $CONFIG_LOG
echo "Count=12, Reduction=8: 6.3M 参数" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG
echo "" >> $CONFIG_LOG

# 运行每个消融实验
for config in "${FGA_CONFIGS[@]}"
do
    # 解析配置
    IFS='|' read -r exp_name fga_count fga_reduction description <<< "$config"
    
    echo "========================================" | tee -a $CONFIG_LOG
    echo "开始FGA参数实验: $exp_name" | tee -a $CONFIG_LOG
    echo "描述: $description" | tee -a $CONFIG_LOG
    echo "配置: fga_count=$fga_count, fga_reduction_factor=$fga_reduction" | tee -a $CONFIG_LOG
    echo "========================================" | tee -a $CONFIG_LOG
    echo "" >> $CONFIG_LOG
    
    # 生成时间戳
    current_time=$(date +"%Y%m%d_%H%M%S")
    RUN_NAME="fga_ablation_${exp_name}_${current_time}"
    OUTPUT_PATH="${ABLATION_ROOT}/${exp_name}"
    mkdir -p $OUTPUT_PATH
    
    # 运行训练
    TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
        --input_size 256 \
        --transform_mode 'crop' \
        --model DLDINOv3_FGA_Ablation \
        --dinov3_pretrained_path $DINOV3_PATH \
        --data_path "$TRAIN_DATASET" \
        --eval_data_path "$EVAL_DATASET" \
        --save_ckpt_freq 1 \
        --batch_size $BATCH_SIZE \
        --blr $LR \
        --weight_decay $WEIGHT_DECAY \
        --warmup_epochs $WARMUP_EPOCHS \
        --epochs $EPOCHS \
        --seed $SEED \
        --num_workers $NUM_WORKERS \
        --output_dir $OUTPUT_PATH \
        --use_swanlab \
        --project_name "FGA_Params_Ablation" \
        --run_name "$RUN_NAME" \
        --use_dino True \
        --use_dino_fga True \
        --dino_fga_count $fga_count \
        --dino_fga_reduction_factor $fga_reduction \
        --dino_fga_dropout_prob 0.1 \
        --use_dwt True \
        --use_laplace True \
        --use_hema True \
        2>&1 | tee -a $OUTPUT_PATH/log_train.log
    
    echo "完成实验: $exp_name" | tee -a $CONFIG_LOG
    echo "" >> $CONFIG_LOG
    
    # 短暂休息，避免GPU过热
    sleep 10
done

echo "========================================" | tee -a $CONFIG_LOG
echo "所有FGA参数消融实验完成！" | tee -a $CONFIG_LOG
echo "结果保存在: $ABLATION_ROOT" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG

# 生成结果汇总
echo ""
echo "生成结果汇总..."
python scripts/summarize_fga_ablation.py --result_dir $ABLATION_ROOT


