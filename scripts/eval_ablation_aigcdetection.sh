#!/bin/bash

# 消融实验模型评估脚本 - AIGCDetectionBenchMark测试集
# 测试每个消融实验的最佳模型在AIGCDetectionBenchMark上的表现

GPU_NUM=4
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12499

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# AIGCDetectionBenchMark测试集路径
AIGC_TEST="/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test"

# 消融实验结果根目录
ABLATION_ROOT="results/ablation_study"

# DINOv3模型路径
DINOV3_PATH="pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# 消融实验配置（与训练时保持一致）
# 格式: "实验名称|use_dino|use_fga|use_dwt|use_laplace|use_hema"
declare -A ABLATION_CONFIGS
ABLATION_CONFIGS["full_model"]="True|True|True|True|True"
ABLATION_CONFIGS["no_fga"]="True|False|True|True|True"
ABLATION_CONFIGS["no_hema"]="True|True|True|True|False"
ABLATION_CONFIGS["dwt_only"]="True|True|True|False|True"
ABLATION_CONFIGS["laplace_only"]="True|True|False|True|True"
ABLATION_CONFIGS["no_dino"]="False|False|True|True|True"
ABLATION_CONFIGS["dwt_only_no_hema"]="True|True|True|False|False"
ABLATION_CONFIGS["minimal"]="True|False|True|False|False"

# 创建评估结果汇总文件
EVAL_SUMMARY="${ABLATION_ROOT}/aigcdetection_eval_summary.txt"
echo "消融实验AIGCDetectionBenchMark评估汇总 - $(date)" > $EVAL_SUMMARY
echo "========================================" >> $EVAL_SUMMARY
echo "" >> $EVAL_SUMMARY

# 遍历每个消融实验
for exp_name in "${!ABLATION_CONFIGS[@]}"
do
    echo "========================================" | tee -a $EVAL_SUMMARY
    echo "评估实验: $exp_name" | tee -a $EVAL_SUMMARY
    echo "========================================" | tee -a $EVAL_SUMMARY
    
    # 实验目录
    EXP_DIR="${ABLATION_ROOT}/${exp_name}"
    CHECKPOINT_PATH="${EXP_DIR}/checkpoint-best.pth"
    
    # 检查checkpoint是否存在
    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "警告: checkpoint不存在 - $CHECKPOINT_PATH" | tee -a $EVAL_SUMMARY
        echo "跳过此实验..." | tee -a $EVAL_SUMMARY
        echo "" >> $EVAL_SUMMARY
        continue
    fi
    
    # 解析配置
    IFS='|' read -r use_dino use_fga use_dwt use_laplace use_hema <<< "${ABLATION_CONFIGS[$exp_name]}"
    
    echo "配置: use_dino=$use_dino, use_fga=$use_fga, use_dwt=$use_dwt, use_laplace=$use_laplace, use_hema=$use_hema" | tee -a $EVAL_SUMMARY
    echo "Checkpoint: $CHECKPOINT_PATH" | tee -a $EVAL_SUMMARY
    echo "" | tee -a $EVAL_SUMMARY
    
    # 构建消融参数
    ABLATION_ARGS=""
    ABLATION_ARGS="$ABLATION_ARGS --use_dino $use_dino"
    ABLATION_ARGS="$ABLATION_ARGS --use_dino_fga $use_fga"
    ABLATION_ARGS="$ABLATION_ARGS --use_dwt $use_dwt"
    ABLATION_ARGS="$ABLATION_ARGS --use_laplace $use_laplace"
    ABLATION_ARGS="$ABLATION_ARGS --use_hema $use_hema"
    
    # 创建评估结果目录
    EVAL_OUTPUT="${EXP_DIR}/eval_results"
    mkdir -p $EVAL_OUTPUT
    
    # 运行评估
    echo "开始评估..." | tee -a $EVAL_SUMMARY
    TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
        --input_size 256 \
        --transform_mode 'crop' \
        --model DLDINOv3_FGA_Ablation \
        --dinov3_pretrained_path $DINOV3_PATH \
        --eval_data_path "$AIGC_TEST" \
        --batch_size 64 \
        --num_workers 16 \
        --output_dir "$EVAL_OUTPUT" \
        --resume "$CHECKPOINT_PATH" \
        --use_swanlab \
        --project_name "DLDINOv3_Ablation_Eval_AIGCDetection" \
        --run_name "eval_${exp_name}_AIGCDetection" \
        --eval True \
        $ABLATION_ARGS \
        2>&1 | tee -a ${EXP_DIR}/eval_aigcdetection.log
    
    echo "评估完成: $exp_name" | tee -a $EVAL_SUMMARY
    echo "结果保存在: $EVAL_OUTPUT" | tee -a $EVAL_SUMMARY
    echo "" >> $EVAL_SUMMARY
    
    # 提取评估结果（从日志文件）
    if [ -f "${EXP_DIR}/eval_aigcdetection.log" ]; then
        MEAN_ACC=$(grep "Mean Acc:" ${EXP_DIR}/eval_aigcdetection.log | tail -1 | awk '{print $3}')
        MEAN_AP=$(grep "Mean AP:" ${EXP_DIR}/eval_aigcdetection.log | tail -1 | awk '{print $6}')
        if [ ! -z "$MEAN_ACC" ]; then
            echo "  Mean Acc: $MEAN_ACC" | tee -a $EVAL_SUMMARY
            echo "  Mean AP: $MEAN_AP" | tee -a $EVAL_SUMMARY
        fi
    fi
    echo "" >> $EVAL_SUMMARY
    
    # 短暂休息
    sleep 5
done

echo "========================================" | tee -a $EVAL_SUMMARY
echo "所有评估完成！" | tee -a $EVAL_SUMMARY
echo "汇总结果保存在: $EVAL_SUMMARY" | tee -a $EVAL_SUMMARY
echo "========================================" | tee -a $EVAL_SUMMARY

echo ""
echo "评估完成！请查看以下文件："
echo "  - 汇总文本: $EVAL_SUMMARY"
echo "  - 各实验CSV结果: ${ABLATION_ROOT}/*/eval_results/checkpoint-best.pth_AIGCDetectionBenchMark.csv"
echo "  - 详细日志: ${ABLATION_ROOT}/*/eval_aigcdetection.log"

