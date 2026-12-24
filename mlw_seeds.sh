#!/bin/bash

# Define the list of div_num values
seeds=(605 42 123)
for seed in "${seeds[@]}"; do
    # Define the experiment name dynamically
    exp_name="final_seed_${seed}"
    
    echo "=================================================="
    echo "Starting experiment: ${exp_name} (seed=${seed})"
    echo "=================================================="

    python train.py MLW \
        --seed "${seed}" \
        --experiment_name "${exp_name}" \
        --lr 5e-4 \
        --weight_decay 0.005 \
        --clip_lr 1e-3 \
        --clip_weight_decay 5e-3 \
        --epoch 100 \
        --batchsize 64 \
        --use_div \
        --use_vismask \
        --use_GL \
        --use_textprompt \
        --use_mm_former \
        --mmformer_update_parameters "word_embed,visual_embed,weight_layer,bn,norm" \
        --mm_layers 2 \
        --text_prompt 16 \
        --loss_type ASL \
        --early_stop 10 \
        --augmentation random_erasing \
        --loss_params 2,0
        
    echo "Finished experiment: ${exp_name}"
    echo ""

done