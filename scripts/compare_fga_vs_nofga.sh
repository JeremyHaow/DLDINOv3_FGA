#!/bin/bash

# FGA有无对比实验脚本
# 对比 FGA (c8r8) vs No FGA

GPU_NUM=4
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12792

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# 训练和评估数据集
TRAIN_DATASET="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"

# 测试集列表
TEST_DATASETS=(
    "AIGCDetectionBenchMark|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test"
    "GenImage|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test"
    "AIGIBench|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGIBench/test"
    "UniversalFakeDetect|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/UniversalFakeDetect/test"
    "Self-Synthesis|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Self-Synthesis/test"
    "ForenSynths|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/ForenSynths/test"
    "Chameleon|/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Chameleon/test"
)

# 用于训练时的验证集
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

# 实验配置
RESULT_ROOT="results/fga_vs_nofga"
mkdir -p $RESULT_ROOT

# 配置记录
CONFIG_LOG="${RESULT_ROOT}/experiment_log.txt"
echo "FGA有无对比实验 - $(date)" > $CONFIG_LOG
echo "========================================" >> $CONFIG_LOG
echo "配置1: 有FGA (Count=8, Reduction=8)" >> $CONFIG_LOG
echo "配置2: 无FGA" >> $CONFIG_LOG
echo "========================================" >> $CONFIG_LOG
echo "" >> $CONFIG_LOG

# 定义训练函数
train_and_eval() {
    local exp_name=$1
    local use_fga=$2
    local fga_count=$3
    local fga_reduction=$4
    local description=$5
    
    echo "========================================" | tee -a $CONFIG_LOG
    echo "开始实验: $exp_name" | tee -a $CONFIG_LOG
    echo "描述: $description" | tee -a $CONFIG_LOG
    echo "========================================" | tee -a $CONFIG_LOG
    
    # 生成时间戳和输出目录
    current_time=$(date +"%Y%m%d_%H%M%S")
    RUN_NAME="fga_compare_${exp_name}_${current_time}_5epochs"
    OUTPUT_PATH="${RESULT_ROOT}/${exp_name}_5epochs"
    mkdir -p $OUTPUT_PATH
    
    # 训练
    echo ">>> 步骤1: 训练模型..." | tee -a $CONFIG_LOG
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
        --project_name "FGA_vs_NoFGA" \
        --run_name "$RUN_NAME" \
        --use_dino True \
        --use_dino_fga $use_fga \
        --dino_fga_count $fga_count \
        --dino_fga_reduction_factor $fga_reduction \
        --dino_fga_dropout_prob 0.1 \
        --use_dwt True \
        --use_laplace True \
        --use_hema True \
        2>&1 | tee $OUTPUT_PATH/log_train.log
    
    # 检查checkpoint
    CHECKPOINT_PATH="${OUTPUT_PATH}/checkpoint-best.pth"
    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "错误: 未找到checkpoint: $CHECKPOINT_PATH" | tee -a $CONFIG_LOG
        return 1
    fi
    
    echo ">>> 步骤2: 在所有测试集上评估模型..." | tee -a $CONFIG_LOG
    
    # 循环所有测试集
    for test_config in "${TEST_DATASETS[@]}"
    do
        IFS='|' read -r dataset_name dataset_path <<< "$test_config"
        
        echo "  - 评估 ${dataset_name}..." | tee -a $CONFIG_LOG
        EVAL_OUTPUT="${OUTPUT_PATH}/eval_${dataset_name}"
        mkdir -p $EVAL_OUTPUT
        
        TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model DLDINOv3_FGA_Ablation \
            --dinov3_pretrained_path $DINOV3_PATH \
            --eval_data_path "$dataset_path" \
            --batch_size 256 \
            --num_workers 16 \
            --output_dir "$EVAL_OUTPUT" \
            --resume "$CHECKPOINT_PATH" \
            --use_swanlab \
            --project_name "FGA_vs_NoFGA_Eval" \
            --run_name "eval_${exp_name}_${dataset_name}" \
            --eval True \
            --use_dino True \
            --use_dino_fga $use_fga \
            --use_dwt True \
            --use_laplace True \
            --use_hema True \
            --dino_fga_count $fga_count \
            --dino_fga_reduction_factor $fga_reduction \
            --dino_fga_dropout_prob 0.1 \
            2>&1 | tee ${OUTPUT_PATH}/eval_${dataset_name}.log
    done
    
    # 提取结果
    echo "" | tee -a $CONFIG_LOG
    echo ">>> 实验结果: $exp_name" | tee -a $CONFIG_LOG
    echo "----------------------------------------" | tee -a $CONFIG_LOG
    
    # 提取所有测试集结果
    for test_config in "${TEST_DATASETS[@]}"
    do
        IFS='|' read -r dataset_name dataset_path <<< "$test_config"
        LOG_FILE="${OUTPUT_PATH}/eval_${dataset_name}.log"
        
        if [ -f "$LOG_FILE" ]; then
            MEAN_ACC=$(grep "Mean Acc:" $LOG_FILE | tail -1 | awk '{print $3}')
            MEAN_AP=$(grep "Mean AP:" $LOG_FILE | tail -1 | awk '{print $6}')
            echo "${dataset_name} - Acc: $MEAN_ACC, AP: $MEAN_AP" | tee -a $CONFIG_LOG
        fi
    done
    
    echo "========================================" | tee -a $CONFIG_LOG
    echo "" >> $CONFIG_LOG
    
    # 短暂休息
    sleep 10
}

# ============================================
# 实验1: 有FGA (Count=8, Reduction=8)
# ============================================
train_and_eval \
    "with_fga_c8r8" \
    "True" \
    "8" \
    "8" \
    "有FGA: Count=8, Reduction=8 (每3块共享, 小容量, 4.2M参数)"

# ============================================
# 实验2: 无FGA
# ============================================
train_and_eval \
    "no_fga" \
    "False" \
    "8" \
    "8" \
    "无FGA (fga_count和reduction参数会被忽略)"

# ============================================
# 生成对比总结
# ============================================
echo "" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG
echo "所有实验完成！对比总结" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG
echo "" | tee -a $CONFIG_LOG

# 提取并对比结果 - 为每个测试集生成对比表格
for test_config in "${TEST_DATASETS[@]}"
do
    IFS='|' read -r dataset_name dataset_path <<< "$test_config"
    
    echo "" | tee -a $CONFIG_LOG
    echo "测试集: ${dataset_name}" | tee -a $CONFIG_LOG
    echo "----------------------------------------" | tee -a $CONFIG_LOG
    printf "%-20s %-15s %-15s\n" "配置" "准确率(Acc)" "平均精度(AP)" | tee -a $CONFIG_LOG
    printf "%-20s %-15s %-15s\n" "----" "-----------" "------------" | tee -a $CONFIG_LOG
    
    # 有FGA结果
    LOG_FGA="${RESULT_ROOT}/with_fga_c8r8_5epochs/eval_${dataset_name}.log"
    if [ -f "$LOG_FGA" ]; then
        ACC=$(grep "Mean Acc:" $LOG_FGA | tail -1 | awk '{print $3}')
        AP=$(grep "Mean AP:" $LOG_FGA | tail -1 | awk '{print $6}')
        printf "%-20s %-15s %-15s\n" "有FGA (c8r8)" "$ACC" "$AP" | tee -a $CONFIG_LOG
    fi
    
    # 无FGA结果
    LOG_NOFGA="${RESULT_ROOT}/no_fga_5epochs/eval_${dataset_name}.log"
    if [ -f "$LOG_NOFGA" ]; then
        ACC=$(grep "Mean Acc:" $LOG_NOFGA | tail -1 | awk '{print $3}')
        AP=$(grep "Mean AP:" $LOG_NOFGA | tail -1 | awk '{print $6}')
        printf "%-20s %-15s %-15s\n" "无FGA" "$ACC" "$AP" | tee -a $CONFIG_LOG
    fi
    
    echo "----------------------------------------" | tee -a $CONFIG_LOG
done

# 计算平均性能
echo "" | tee -a $CONFIG_LOG
echo "平均性能对比（所有测试集）" | tee -a $CONFIG_LOG
echo "----------------------------------------" | tee -a $CONFIG_LOG

# 初始化计数器
fga_acc_sum=0
fga_ap_sum=0
nofga_acc_sum=0
nofga_ap_sum=0
count=0

for test_config in "${TEST_DATASETS[@]}"
do
    IFS='|' read -r dataset_name dataset_path <<< "$test_config"
    
    # 有FGA
    LOG_FGA="${RESULT_ROOT}/with_fga_c8r8_5epochs/eval_${dataset_name}.log"
    if [ -f "$LOG_FGA" ]; then
        ACC=$(grep "Mean Acc:" $LOG_FGA | tail -1 | awk '{print $3}')
        AP=$(grep "Mean AP:" $LOG_FGA | tail -1 | awk '{print $6}')
        fga_acc_sum=$(echo "$fga_acc_sum + $ACC" | bc)
        fga_ap_sum=$(echo "$fga_ap_sum + $AP" | bc)
    fi
    
    # 无FGA
    LOG_NOFGA="${RESULT_ROOT}/no_fga_5epochs/eval_${dataset_name}.log"
    if [ -f "$LOG_NOFGA" ]; then
        ACC=$(grep "Mean Acc:" $LOG_NOFGA | tail -1 | awk '{print $3}')
        AP=$(grep "Mean AP:" $LOG_NOFGA | tail -1 | awk '{print $6}')
        nofga_acc_sum=$(echo "$nofga_acc_sum + $ACC" | bc)
        nofga_ap_sum=$(echo "$nofga_ap_sum + $AP" | bc)
        count=$((count + 1))
    fi
done

if [ $count -gt 0 ]; then
    fga_acc_avg=$(echo "scale=4; $fga_acc_sum / $count" | bc)
    fga_ap_avg=$(echo "scale=4; $fga_ap_sum / $count" | bc)
    nofga_acc_avg=$(echo "scale=4; $nofga_acc_sum / $count" | bc)
    nofga_ap_avg=$(echo "scale=4; $nofga_ap_sum / $count" | bc)
    
    printf "%-20s %-15s %-15s\n" "配置" "平均Acc" "平均AP" | tee -a $CONFIG_LOG
    printf "%-20s %-15s %-15s\n" "----" "--------" "-------" | tee -a $CONFIG_LOG
    printf "%-20s %-15s %-15s\n" "有FGA (c8r8)" "$fga_acc_avg" "$fga_ap_avg" | tee -a $CONFIG_LOG
    printf "%-20s %-15s %-15s\n" "无FGA" "$nofga_acc_avg" "$nofga_ap_avg" | tee -a $CONFIG_LOG
fi

echo "========================================" | tee -a $CONFIG_LOG
echo "" | tee -a $CONFIG_LOG
echo "结果保存在: $RESULT_ROOT" | tee -a $CONFIG_LOG
echo "========================================" | tee -a $CONFIG_LOG

