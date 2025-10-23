#!/bin/bash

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

train_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"
)
eval_datasets=(
    "/eaas/default/groups/public_cluster/home/ganzhihua2010/hqs/data/dataset/GenImage/test"
)

MODEL="DLDINOv3_FGA_Plus"

# 使用现有的训练目录
OUTPUT_PATH="results/DLDINOv3_FGA_Plus/DLDINOv3_FGA_Plus_val_GenImage20251020_155728"

for train_dataset in "${train_datasets[@]}"
do
    for eval_dataset in "${eval_datasets[@]}"
    do
        echo "Resuming training from checkpoint-6.pth..."
        echo "Output directory: $OUTPUT_PATH"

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
            --num_workers 16 \
            --output_dir $OUTPUT_PATH \
            --use_swanlab \
            --project_name "DLDINOv3_FGA_Plus" \
            --run_name "DLDINOv3_FGA_Plus_val_GenImage20251020_155728" \
            --resume $OUTPUT_PATH/checkpoint-6.pth \
        2>&1 | tee -a $OUTPUT_PATH/log_train_resume.log

    done
done
