#!/bin/bash

# 1. Original experiment with all features enabled

echo "Running: ablation_no_mm_former"
python train.py transient \
    --seed 123 \
    --experiment_name "final_seed_123" \
    --lr 0.001 \
    --weight_decay 0.05 \
    --clip_lr 1e-3 \
    --clip_weight_decay 1e-2 \
    --epoch 100 \
    --batchsize 64 \
    --use_mm_former \
    --mm_layers 2 \
    --use_div \
    --use_vismask \
    --use_GL \
    --use_mm_former\
    --use_textprompt \
    --loss_type BoundaryWeightedClassWeightedLoss \
    --early_stop 10 \
    --augmentation random_erasing \
    --loss_params 0.5,3.0,0.15,0.15

# 2. Ablation: Remove use textprompt (--use_textprompt)
echo "Running: ablation_no_textprompt"
python train.py transient \
    --seed 123 \
    --experiment_name "ablation_no_textprompt_seed_123" \
    --lr 0.001 \
    --weight_decay 0.05 \
    --clip_lr 1e-3 \
    --clip_weight_decay 1e-2 \
    --epoch 100 \
    --batchsize 64 \
    --use_mm_former \
    --use_div \
    --use_vismask \
    --use_GL \
    --loss_type BoundaryWeightedClassWeightedLoss \
    --early_stop 10 \
    --augmentation random_erasing \
    --loss_params 0.5,3.0,0.15,0.15



# 3. Ablation: Remove use mm former (--use_mm_former and --mm_layers 2)
echo "Running: ablation_no_mm_former"
python train.py transient \
    --seed 123 \
    --experiment_name "ablation_no_mm_former_seed_123" \
    --lr 0.001 \
    --weight_decay 0.05 \
    --clip_lr 1e-3 \
    --clip_weight_decay 1e-2 \
    --epoch 100 \
    --batchsize 64 \
    --use_mm_former \
    --use_div \
    --use_vismask \
    --use_GL \
    --use_textprompt \
    --loss_type BoundaryWeightedClassWeightedLoss \
    --early_stop 10 \
    --augmentation random_erasing \
    --loss_params 0.5,3.0,0.15,0.15

# 4. Ablation: Remove use div
echo "Running: ablation_no_div"
python train.py transient \
    --seed 123 \
    --experiment_name "ablation_no_div_seed_123" \
    --lr 0.001 \
    --weight_decay 0.05 \
    --clip_lr 1e-3 \
    --clip_weight_decay 1e-2 \
    --epoch 100 \
    --batchsize 64 \
    --use_mm_former \
    --mm_layers 2 \
    --use_textprompt \
    --loss_type BoundaryWeightedClassWeightedLoss \
    --early_stop 10 \
    --augmentation random_erasing \
    --loss_params 0.5,3.0,0.15,0.15

echo "=================================================="
echo "Ablation Study Completed!"
echo "=================================================="