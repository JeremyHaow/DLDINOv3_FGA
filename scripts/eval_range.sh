#!/bin/bash
GPU_NUM=2
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12298

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

MODEL="DLDINOv3Net"
RESUME_PATH="./results/DLDINOv3Net/DL_DINOv3Net_val_4class_20251009_133113"
START_CHECKPOINT=${1:-11}
END_CHECKPOINT=${2:-11}

eval_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGIBench/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/UniversalFakeDetect/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Self-Synthesis/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/ForenSynths/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Chameleon/test" \
)

for checkpoint_num in $(seq $START_CHECKPOINT $END_CHECKPOINT); do
    CHECKPOINT_FILE="checkpoint-${checkpoint_num}.pth"
    
    for eval_dataset in "${eval_datasets[@]}"
    do
        DATASET_NAME=$(basename $(dirname "$eval_dataset"))
        CHECKPOINT_NAME=$(basename "$CHECKPOINT_FILE" .pth)

        torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 224 \
            --transform_mode 'crop' \
            --model $MODEL \
            --eval_data_path "$eval_dataset" \
            --batch_size 256 \
            --num_workers 16 \
            --output_dir "$RESUME_PATH/eval_results" \
            --resume "$RESUME_PATH/$CHECKPOINT_FILE" \
            --use_swanlab \
            --project_name "DL_DINOv3Net" \
            --run_name "eval_${CHECKPOINT_NAME}_${DATASET_NAME}_val_4class" \
            --eval True
    done
done
