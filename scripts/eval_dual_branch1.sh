#!/bin/bash

GPU_NUM=8
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12345

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

MODEL="DLCLIPNet"

# 可通过环境变量覆盖的常用开关
RESUME_PATH=${RESUME_PATH:-"./results/DualBranchNet/DLCLIPNet/DLCLIPNet_20250914_094410"}  # 修改为你的训练输出目录
CHECKPOINT_FILE=${CHECKPOINT_FILE:-"checkpoint-5.pth"}
INPUT_SIZE=${INPUT_SIZE:-224}                # 若训练用 256，请改为 256
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-16}

# 评估检查点范围（含首尾，可用环境变量覆盖）
START_CKPT=${START_CKPT:-2}
END_CKPT=${END_CKPT:-9}

# 与训练保持一致的模型配置（可按需通过环境变量覆盖）
CLIP_MODEL=${CLIP_MODEL:-"ViT-L/14"}
USE_CLIP=${USE_CLIP:-True}
ENABLE_WSGM=${ENABLE_WSGM:-True}
USE_CLIP_PROJECTION=${USE_CLIP_PROJECTION:-True}   # 若训练用投影层，请设置为 True
CLIP_PROJECTION_DIM=${CLIP_PROJECTION_DIM:-512}
MLP_ACT=${MLP_ACT:-"relu"}
USE_AMP=${USE_AMP:-True}

# 组合仅-flag 类型的布尔开关（为 True 时才追加到命令）
EXTRA_FLAGS=""
if [ "$USE_AMP" = "True" ] || [ "$USE_AMP" = "true" ] || [ "$USE_AMP" = "1" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --use_amp"
fi

# 与训练/评测基准一致的数据集清单（可按需增删）
eval_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGIBench/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/UniversalFakeDetect/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Self-Synthesis/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/ForenSynths/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Chameleon/test" \
)

for ckpt_idx in $(seq $START_CKPT $END_CKPT)
do
    CHECKPOINT_FILE="checkpoint-${ckpt_idx}.pth"

    if [ ! -f "$RESUME_PATH/$CHECKPOINT_FILE" ]; then
        echo "未找到检查点，跳过: $RESUME_PATH/$CHECKPOINT_FILE"
        continue
    fi

    for eval_dataset in "${eval_datasets[@]}"
    do
        DATASET_NAME=$(basename $(dirname "$eval_dataset"))
        CHECKPOINT_NAME=$(basename "$CHECKPOINT_FILE" .pth)

        torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size $INPUT_SIZE \
            --transform_mode 'crop' \
            --model $MODEL \
            --eval_data_path "$eval_dataset" \
            --batch_size $BATCH_SIZE \
            --num_workers $NUM_WORKERS \
            --output_dir "$RESUME_PATH/eval_all_results" \
            --resume "$RESUME_PATH/$CHECKPOINT_FILE" \
            --use_swanlab \
            --project_name "DualBranchNet" \
            --run_name "eval_${CHECKPOINT_NAME}_${DATASET_NAME}_DualBranchNet" \
            --eval True \
            --clip_model "$CLIP_MODEL" \
            --use_clip $USE_CLIP \
            --enable_wsgm $ENABLE_WSGM \
            --use_clip_projection $USE_CLIP_PROJECTION \
            --clip_projection_dim $CLIP_PROJECTION_DIM \
            --mlp_hidden_dims 512 256 \
            --mlp_activation "$MLP_ACT" \
            --pretrained True \
            $EXTRA_FLAGS
    done
done


