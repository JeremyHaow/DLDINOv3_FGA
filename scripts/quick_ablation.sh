#!/bin/bash
# 快速消融实验脚本 - 用于快速测试单个实验配置

GPU_NUM=4
BATCH_SIZE=32
EPOCHS=10
LR=1e-3

# 训练和评估数据集
TRAIN_DATASET="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"
EVAL_DATASET="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test"
DINOV3_PATH="pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# 检查参数
if [ $# -lt 5 ]; then
    echo "用法: $0 <实验名称> <use_dino> <use_fga> <use_dwt> <use_laplace> <use_hema>"
    echo ""
    echo "示例:"
    echo "  $0 my_experiment True True True False True"
    echo ""
    echo "预定义实验配置:"
    echo "  1. 完整模型:       $0 full_model True True True True True"
    echo "  2. 移除FGA:        $0 no_fga True False True True True"
    echo "  3. 移除HEMA:       $0 no_hema True True True True False"
    echo "  4. 仅DWT:          $0 dwt_only True True True False True"
    echo "  5. 仅Laplace:      $0 laplace_only True True False True True"
    echo "  6. 移除DINOv3:     $0 no_dino False False True True True"
    echo ""
    exit 1
fi

EXP_NAME=$1
USE_DINO=$2
USE_FGA=$3
USE_DWT=$4
USE_LAPLACE=$5
USE_HEMA=$6

# 生成时间戳
current_time=$(date +"%Y%m%d_%H%M%S")
RUN_NAME="ablation_${EXP_NAME}_${current_time}"
OUTPUT_PATH="results/ablation_study/${EXP_NAME}"
mkdir -p $OUTPUT_PATH

echo "=========================================="
echo "运行消融实验: $EXP_NAME"
echo "=========================================="
echo "配置:"
echo "  - use_dino:    $USE_DINO"
echo "  - use_fga:     $USE_FGA"
echo "  - use_dwt:     $USE_DWT"
echo "  - use_laplace: $USE_LAPLACE"
echo "  - use_hema:    $USE_HEMA"
echo "=========================================="
echo ""

# 运行训练
TORCH_SHOW_CPP_STACKTRACES=1 torchrun --nproc_per_node=$GPU_NUM main_finetune.py \
    --input_size 256 \
    --transform_mode 'crop' \
    --model DLDINOv3_FGA_Ablation \
    --dinov3_pretrained_path $DINOV3_PATH \
    --data_path "$TRAIN_DATASET" \
    --eval_data_path "$EVAL_DATASET" \
    --use_dino $USE_DINO \
    --use_dino_fga $USE_FGA \
    --use_dwt $USE_DWT \
    --use_laplace $USE_LAPLACE \
    --use_hema $USE_HEMA \
    --save_ckpt_freq 1 \
    --batch_size $BATCH_SIZE \
    --blr $LR \
    --weight_decay 0.01 \
    --warmup_epochs 0 \
    --epochs $EPOCHS \
    --seed 42 \
    --num_workers 16 \
    --output_dir $OUTPUT_PATH \
    --use_swanlab \
    --project_name "DLDINOv3_Ablation_Study" \
    --run_name "$RUN_NAME" \
    2>&1 | tee -a $OUTPUT_PATH/log_train.log

echo ""
echo "=========================================="
echo "实验完成: $EXP_NAME"
echo "结果保存在: $OUTPUT_PATH"
echo "=========================================="

