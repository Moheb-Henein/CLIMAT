#!/bin/bash

# Define the list of div_num values you want to test
DIV_NUMS=(2 3 4 5 6)

for val in "${DIV_NUMS[@]}"; do
    echo "========================================================"
    echo "Running experiment with div_num = $val"
    echo "========================================================"
    
    python train.py transient \
        --lr 1e-4 \
        --use_div \
        --use_vismask \
        --use_GL \
        --use_textprompt \
        --use_mm_former \
        --mm_layers 2 \
        --text_prompt 8 \
        --weight_decay 0.001 \
        --clip_lr 1e-4 \
        --clip_weight_decay 1e-3 \
        --use_tta \
        --div_num "$val" \
        --experiment_name "transient_div_$val"
        
    echo "Finished div_num = $val"
    echo ""
done

echo "All experiments completed successfully!"