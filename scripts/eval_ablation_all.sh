#!/bin/bash

# 消融实验模型全面评估脚本
# 在多个测试集上评估每个消融实验的最佳模型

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

# 测试数据集列表
eval_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/ForenSynths/test" \
)

# 消融实验结果根目录
ABLATION_ROOT="results/ablation_study"

# DINOv3模型路径
DINOV3_PATH="pretrained/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

# 消融实验配置
declare -A ABLATION_CONFIGS
ABLATION_CONFIGS["full_model"]="True|True|True|True|True"
ABLATION_CONFIGS["no_fga"]="True|False|True|True|True"
ABLATION_CONFIGS["no_hema"]="True|True|True|True|False"
ABLATION_CONFIGS["dwt_only"]="True|True|True|False|True"
ABLATION_CONFIGS["laplace_only"]="True|True|False|True|True"
ABLATION_CONFIGS["no_dino"]="False|False|True|True|True"
ABLATION_CONFIGS["dwt_only_no_hema"]="True|True|True|False|False"
ABLATION_CONFIGS["minimal"]="True|False|True|False|False"

# 创建总体评估汇总文件
MASTER_SUMMARY="${ABLATION_ROOT}/all_datasets_eval_summary.txt"
echo "消融实验全面评估汇总 - $(date)" > $MASTER_SUMMARY
echo "========================================" >> $MASTER_SUMMARY
echo "" >> $MASTER_SUMMARY

# 遍历每个实验
for exp_name in "${!ABLATION_CONFIGS[@]}"
do
    echo "" | tee -a $MASTER_SUMMARY
    echo "========================================" | tee -a $MASTER_SUMMARY
    echo "实验: $exp_name" | tee -a $MASTER_SUMMARY
    echo "========================================" | tee -a $MASTER_SUMMARY
    
    # 实验目录
    EXP_DIR="${ABLATION_ROOT}/${exp_name}"
    CHECKPOINT_PATH="${EXP_DIR}/checkpoint-best.pth"
    
    # 检查checkpoint
    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "⚠️  Checkpoint不存在，跳过: $CHECKPOINT_PATH" | tee -a $MASTER_SUMMARY
        continue
    fi
    
    # 解析配置
    IFS='|' read -r use_dino use_fga use_dwt use_laplace use_hema <<< "${ABLATION_CONFIGS[$exp_name]}"
    
    echo "配置: DINO=$use_dino, FGA=$use_fga, DWT=$use_dwt, Laplace=$use_laplace, HEMA=$use_hema" | tee -a $MASTER_SUMMARY
    echo "" | tee -a $MASTER_SUMMARY
    
    # 构建消融参数
    ABLATION_ARGS="--use_dino $use_dino --use_dino_fga $use_fga --use_dwt $use_dwt --use_laplace $use_laplace --use_hema $use_hema"
    
    # 在每个数据集上评估
    for eval_dataset in "${eval_datasets[@]}"
    do
        DATASET_NAME=$(basename $(dirname "$eval_dataset"))
        
        echo "  📊 评估数据集: $DATASET_NAME" | tee -a $MASTER_SUMMARY
        
        # 创建评估结果目录
        EVAL_OUTPUT="${EXP_DIR}/eval_results"
        mkdir -p $EVAL_OUTPUT
        
        # 运行评估
        TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model DLDINOv3_FGA_Ablation \
            --dinov3_pretrained_path $DINOV3_PATH \
            --eval_data_path "$eval_dataset" \
            --batch_size 64 \
            --num_workers 16 \
            --output_dir "$EVAL_OUTPUT" \
            --resume "$CHECKPOINT_PATH" \
            --use_swanlab \
            --project_name "DLDINOv3_Ablation_Eval_All" \
            --run_name "eval_${exp_name}_${DATASET_NAME}" \
            --eval True \
            $ABLATION_ARGS \
            2>&1 | tee ${EXP_DIR}/eval_${DATASET_NAME}.log
        
        # 提取结果
        LOG_FILE="${EXP_DIR}/eval_${DATASET_NAME}.log"
        if [ -f "$LOG_FILE" ]; then
            MEAN_ACC=$(grep "Mean Acc:" $LOG_FILE | tail -1 | awk '{print $3}')
            MEAN_AP=$(grep "Mean AP:" $LOG_FILE | tail -1 | awk '{print $6}')
            if [ ! -z "$MEAN_ACC" ]; then
                echo "      Acc: $MEAN_ACC, AP: $MEAN_AP" | tee -a $MASTER_SUMMARY
            else
                echo "      结果提取失败" | tee -a $MASTER_SUMMARY
            fi
        fi
        
        # 短暂休息
        sleep 3
    done
    
    echo "" >> $MASTER_SUMMARY
done

echo "" | tee -a $MASTER_SUMMARY
echo "========================================" | tee -a $MASTER_SUMMARY
echo "✅ 所有评估完成！" | tee -a $MASTER_SUMMARY
echo "========================================" | tee -a $MASTER_SUMMARY

# 对每个数据集生成汇总
for eval_dataset in "${eval_datasets[@]}"
do
    DATASET_NAME=$(basename $(dirname "$eval_dataset"))
    echo "" | tee -a $MASTER_SUMMARY
    echo "📈 生成 $DATASET_NAME 汇总..." | tee -a $MASTER_SUMMARY
    python scripts/summarize_ablation_eval.py --result_dir $ABLATION_ROOT --dataset $DATASET_NAME
done

echo ""
echo "✨ 全部完成！"
echo ""
echo "📁 结果文件："
echo "  - 总体汇总: $MASTER_SUMMARY"
echo "  - 各数据集汇总: ${ABLATION_ROOT}/ablation_eval_*_summary.csv"
echo "  - 详细日志: ${ABLATION_ROOT}/*/eval_*.log"
echo "  - CSV结果: ${ABLATION_ROOT}/*/eval_results/*.csv"

