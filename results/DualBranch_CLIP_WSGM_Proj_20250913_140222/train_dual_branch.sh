#!/bin/bash

GPU_NUM=8
WORLD_SIZE=1
RANK=0
MASTER_ADDR=localhost
MASTER_PORT=12777   

DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_NUM \
    --nnodes $WORLD_SIZE \
    --node_rank $RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

train_datasets=(
    "/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/train"
)
eval_datasets=(
    "/home/ganzhihua2010/hqs/data/dataset/train_ForenSynths/val"
)

MODEL="DualBranchNet"

# for train_dataset in "${train_datasets[@]}" 
# do
#     for eval_dataset in "${eval_datasets[@]}" 
#     do

#         current_time=$(date +"%Y%m%d_%H%M%S")
#         RUN_NAME="DualBranch_CLIP_WSGM_${current_time}"
#         OUTPUT_PATH="results/$MODEL/$RUN_NAME"
#         mkdir -p $OUTPUT_PATH

#         TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
#             --input_size 224 \
#             --transform_mode 'crop' \
#             --model $MODEL \
#             --data_path "$train_dataset" \
#             --eval_data_path "$eval_dataset" \
#             --save_ckpt_freq 1 \
#             --batch_size 32 \
#             --blr 1e-4 \
#             --weight_decay 0.01 \
#             --clip_grad 1.0 \
#             --warmup_epochs 2 \
#             --epochs 30 \
#             --seed 42 \
#             --num_workers 16 \
#             --output_dir $OUTPUT_PATH \
#             --use_swanlab \
#             --project_name "DualBranchNet" \
#             --run_name "$RUN_NAME" \
#             --clip_model "ViT-L/14" \
#             --use_clip True \
#             --enable_wsgm True \
#             --use_clip_projection False \
#             --clip_projection_dim 512 \
#             --mlp_hidden_dims 512 256 \
#             --mlp_activation "relu" \
#             --pretrained True \
#         2>&1 | tee -a $OUTPUT_PATH/log_train.log

#     done
# done

# 创建一个带投影层的训练配置
for train_dataset in "${train_datasets[@]}" 
do
    for eval_dataset in "${eval_datasets[@]}" 
    do

        current_time=$(date +"%Y%m%d_%H%M%S")
        RUN_NAME="DualBranch_CLIP_WSGM_Proj_${current_time}"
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
            --blr 5e-4 \
            --weight_decay 0.01 \
            --warmup_epochs 2 \
            --epochs 30 \
            --seed 42 \
            --num_workers 16 \
            --output_dir $OUTPUT_PATH \
            --use_swanlab \
            --project_name "DualBranchNet" \
            --run_name "$RUN_NAME" \
            --clip_model "ViT-L/14" \
            --use_clip True \
            --enable_wsgm True \
            --use_clip_projection True \
            --clip_projection_dim 512 \
            --mlp_hidden_dims 512 256 \
            --mlp_activation "relu" \
            --pretrained True \
        2>&1 | tee -a $OUTPUT_PATH/log_train.log

    done
done

# # 创建一个更深MLP的配置
# for train_dataset in "${train_datasets[@]}" 
# do
#     for eval_dataset in "${eval_datasets[@]}" 
#     do

#         current_time=$(date +"%Y%m%d_%H%M%S")
#         RUN_NAME="DualBranch_DeepMLP_${current_time}"
#         OUTPUT_PATH="results/$MODEL/$RUN_NAME"
#         mkdir -p $OUTPUT_PATH

#         TORCH_SHOW_CPP_STACKTRACES=1 torchrun $DISTRIBUTED_ARGS main_finetune.py \
#             --input_size 256 \
#             --transform_mode 'crop' \
#             --model $MODEL \
#             --data_path "$train_dataset" \
#             --eval_data_path "$eval_dataset" \
#             --save_ckpt_freq 1 \
#             --batch_size 24 \
#             --blr 3e-4 \
#             --weight_decay 0.01 \
#             --warmup_epochs 3 \
#             --epochs 30 \
#             --seed 42 \
#             --num_workers 16 \
#             --output_dir $OUTPUT_PATH \
#             --use_swanlab \
#             --project_name "DualBranchNet" \
#             --run_name "$RUN_NAME" \
#             --clip_model "ViT-L/14" \
#             --use_clip True \
#             --enable_wsgm True \
#             --use_clip_projection True \
#             --clip_projection_dim 512 \
#             --mlp_hidden_dims 1024 512 256 128 \
#             --mlp_activation "gelu" \
#             --pretrained True \
#         2>&1 | tee -a $OUTPUT_PATH/log_train.log

#     done
# done
