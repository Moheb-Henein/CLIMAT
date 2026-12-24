#!/bin/bash

# Define the list of div_num values
div_nums=(2 3 5 8 16)
seeds=(605 42 123)
for seed in "${seeds[@]}"; do
    for div_num in "${div_nums[@]}"; do
        # Define the experiment name dynamically
        exp_name="final_seed_${seed}_div_${div_num}"
        
        echo "=================================================="
        echo "Starting experiment: ${exp_name} (seed=${seed}, div_num=${div_num})"
        echo "=================================================="

        python train.py transient \
            --seed "${seed}" \
            --experiment_name "${exp_name}" \
            --div_num "${div_num}" \
            --lr 0.001 \
            --weight_decay 0.05 \
            --clip_lr 1e-3 \
            --clip_weight_decay 1e-2 \
            --epoch 100 \
            --batchsize 64 \
            --use_div \
            --use_vismask \
            --use_GL \
            --use_textprompt \
            --use_mm_former \
            --mm_layers 2 \
            --text_prompt 16 \
            --loss_type BoundaryWeightedClassWeightedLoss \
            --early_stop 10 \
            --augmentation random_erasing \
            --loss_params 0.5,3.0,0.15,0.15
            
        echo "Finished experiment: ${exp_name}"
        echo ""
    done
done
