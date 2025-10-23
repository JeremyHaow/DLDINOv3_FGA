#!/bin/bash
GPU_NUM=4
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
RESUME_PATH="./results/DLDINOv3_FGA/DLDINOv3Net_FGA_noproj_20251021_204644"
CHECKPOINT_FILE="checkpoint-best.pth"

eval_datasets=(
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGCDetectionBenchMark/test" \
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test" \
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/AIGIBench/test" \
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/UniversalFakeDetect/test" \
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Self-Synthesis/test" \
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/ForenSynths/test" \
    # "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/Chameleon/test" \
)

# JPEG compression levels for robustness testing 
jpeg_levels=(50 60 70 80 90 100)

for eval_dataset in "${eval_datasets[@]}"
do
    DATASET_NAME=$(basename $(dirname "$eval_dataset"))
    CHECKPOINT_NAME=$(basename "$CHECKPOINT_FILE" .pth)

    for q in "${jpeg_levels[@]}"; do
        torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model $MODEL \
            --eval_data_path "$eval_dataset" \
            --batch_size 256 \
            --num_workers 16 \
            --output_dir "$RESUME_PATH/eval_results_robust_jpeg" \
            --resume "$RESUME_PATH/$CHECKPOINT_FILE" \
            --use_swanlab \
            --project_name "DLDINOv3Net_FGA_noproj" \
            --run_name "robust_jpeg${q}_${CHECKPOINT_NAME}_${DATASET_NAME}" \
            --eval True \
            --jpeg_factor $q
    done
done


