#!/bin/bash

# 消融实验脚本 - DLDINOv3_FGA网络
# 系统地测试每个组件的贡献

GPU_NUM=4
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12789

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
EPOCHS=10
LR=1e-3
WEIGHT_DECAY=0.01
WARMUP_EPOCHS=0
SEED=42
NUM_WORKERS=16

# DINOv3模型路径
DINOV3_PATH="pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# 消融实验配置列表
# 格式: "实验名称|use_dino|use_fga|use_dwt|use_laplace|use_hema|描述"
ABLATION_CONFIGS=(
    # 1. 完整模型（Baseline）
    "full_model|True|True|True|True|True|完整模型-所有组件启用"
    
    # 2. 移除FGA适配器
    "no_fga|True|False|True|True|True|移除FGA适配器"
    
    # 3. 移除HEMA注意力
    "no_hema|True|True|True|True|False|移除HEMA注意力模块"
    
    # 4. 只使用DWT（移除Laplace）
    "dwt_only|True|True|True|False|True|只使用DWT高频特征"
    
    # 5. 只使用Laplace（移除DWT）
    "laplace_only|True|True|False|True|True|只使用Laplace锐化特征"
    
    # 6. 移除DINOv3分支
    "no_dino|False|False|True|True|True|移除DINOv3分支-仅使用Fusion分支"
    
    # 7. 移除DWT和Laplace（只保留基础卷积）
    "dwt_only_no_hema|True|True|True|False|False|DWT特征+无HEMA"
    
    # 8. 移除所有高级组件
    "minimal|True|False|True|False|False|最小配置-DWT+无FGA+无HEMA"
)

# 创建消融实验结果目录
ABLATION_ROOT="results/ablation_study"
mkdir -p $ABLATION_ROOT

# 创建实验配置记录文件
CONFIG_LOG="${ABLATION_ROOT}/ablation_configs.txt"
echo "消融实验配置记录 - $(date)" > $CONFIG_LOG
echo "========================================" >> $CONFIG_LOG
echo "" >> $CONFIG_LOG

# 运行每个消融实验
for config in "${ABLATION_CONFIGS[@]}"
do
    # 解析配置
    IFS='|' read -r exp_name use_dino use_fga use_dwt use_laplace use_hema description <<< "$config"
    
    echo "========================================" | tee -a $CONFIG_LOG
    echo "开始消融实验: $exp_name" | tee -a $CONFIG_LOG
    echo "描述: $description" | tee -a $CONFIG_LOG
    echo "配置: use_dino=$use_dino, use_fga=$use_fga, use_dwt=$use_dwt, use_laplace=$use_laplace, use_hema=$use_hema" | tee -a $CONFIG_LOG
    echo "========================================" | tee -a $CONFIG_LOG
    echo "" >> $CONFIG_LOG
    
    # 生成时间戳
    current_time=$(date +"%Y%m%d_%H%M%S")
    RUN_NAME="ablation_${exp_name}_${current_time}"
    OUTPUT_PATH="${ABLATION_ROOT}/${exp_name}"
    mkdir -p $OUTPUT_PATH
    
    # 根据配置设置命令行参数
    ABLATION_ARGS=""
    
    # use_dino参数
    if [ "$use_dino" = "True" ]; then
        ABLATION_ARGS="$ABLATION_ARGS --use_dino True"
    else
        ABLATION_ARGS="$ABLATION_ARGS --use_dino False"
    fi
    
    # use_fga参数
    if [ "$use_fga" = "True" ]; then
        ABLATION_ARGS="$ABLATION_ARGS --use_dino_fga True"
    else
        ABLATION_ARGS="$ABLATION_ARGS --use_dino_fga False"
    fi
    
    # use_dwt参数
    if [ "$use_dwt" = "True" ]; then
        ABLATION_ARGS="$ABLATION_ARGS --use_dwt True"
    else
        ABLATION_ARGS="$ABLATION_ARGS --use_dwt False"
    fi
    
    # use_laplace参数
    if [ "$use_laplace" = "True" ]; then
        ABLATION_ARGS="$ABLATION_ARGS --use_laplace True"
    else
        ABLATION_ARGS="$ABLATION_ARGS --use_laplace False"
    fi
    
    # use_hema参数
    if [ "$use_hema" = "True" ]; then
        ABLATION_ARGS="$ABLATION_ARGS --use_hema True"
    else
        ABLATION_ARGS="$ABLATION_ARGS --use_hema False"
    fi
    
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
        --project_name "DLDINOv3_Ablation_Study" \
        --run_name "$RUN_NAME" \
        $ABLATION_ARGS \
        2>&1 | tee -a $OUTPUT_PATH/log_train.log
    
    echo "完成实验: $exp_name" | tee -a $CONFIG_LOG
    echo "" >> $CONFIG_LOG
    
    # 短暂休息，避免GPU过热
    sleep 10
done

echo "========================================" | tee -a $CONFIG_LOG
echo "所有消融实验完成！" | tee -a $CONFIG_LOG
echo "结果保存在: $ABLATION_ROOT" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG

# 生成结果汇总脚本
python scripts/summarize_ablation_results.py --result_dir $ABLATION_ROOT

