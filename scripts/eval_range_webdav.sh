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

MODEL="DLDINOv3_FGA"
RESUME_PATH="./results/DLDINOv3_FGA/DLDINOv3Net_FGA_1gpu_lr1e-3_wd0.01_we0_20251013_205629"
START_CHECKPOINT=${1:-11}
END_CHECKPOINT=${2:-11}

eval_datasets=(
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/AIGCDetectionBenchMark/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/GenImage/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/AIGIBench/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/UniversalFakeDetect/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/Self-Synthesis/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/ForenSynths/test" \
    "/webdav/'Storage(default)'/'ProjectGroup(public_cluster)'/hqs/data/dataset/Chameleon/test" \
)

for checkpoint_num in $(seq $START_CHECKPOINT $END_CHECKPOINT); do
    CHECKPOINT_FILE="checkpoint-${checkpoint_num}.pth"
    
    for eval_dataset in "${eval_datasets[@]}"
    do
        DATASET_NAME=$(basename $(dirname "$eval_dataset"))
        CHECKPOINT_NAME=$(basename "$CHECKPOINT_FILE" .pth)

        torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model $MODEL \
            --eval_data_path "$eval_dataset" \
            --batch_size 256 \
            --num_workers 16 \
            --output_dir "$RESUME_PATH/eval_results" \
            --resume "$RESUME_PATH/$CHECKPOINT_FILE" \
            --use_swanlab \
            --project_name "DLDINOv3Net_FGA" \
            --run_name "eval_${CHECKPOINT_NAME}_${DATASET_NAME}_1_GPU" \
            --eval True
    done
done

