#!/bin/bash

GPU_NUM=1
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

train_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"
)
eval_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/val"
)

MODEL="DLDINOv3_FGA"

for train_dataset in "${train_datasets[@]}"
do
    for eval_dataset in "${eval_datasets[@]}"
    do

        current_time=$(date +"%Y%m%d_%H%M%S")
        RUN_NAME="DLDINOv3Net_FGA_1gpu_lr1e-3_wd0.01_we0_val4class_${current_time}"
        OUTPUT_PATH="results/$MODEL/$RUN_NAME"
        mkdir -p $OUTPUT_PATH

        TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
            --input_size 256 \
            --transform_mode 'crop' \
            --model $MODEL \
            --data_path "$train_dataset" \
            --eval_data_path "$eval_dataset" \
            --save_ckpt_freq 1 \
            --batch_size 32 \
            --blr 1e-3 \
            --weight_decay 0.01 \
            --warmup_epochs 0 \
            --epochs 10 \
            --seed 42 \
            --num_workers 32 \
            --output_dir $OUTPUT_PATH \
            --use_swanlab \
            --project_name "DLDINOv3Net_FGA" \
            --run_name "$RUN_NAME" \
        2>&1 | tee -a $OUTPUT_PATH/log_train.log

    done
done


