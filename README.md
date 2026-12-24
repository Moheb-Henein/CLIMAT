# CLIMAT: CLIP-based Localized Intercorrelated Multilabel Atmospheric Transformer

<div align="center">
 
 **Vision-Language Model for Multi-Label Weather and Attribute Classification**
 
 ------
 
</div>

## Overview

CLIMAT is a vision-language model for multi-label weather and attribute recognition. It leverages CLIP (Contrastive Language-Image Pre-training) combined with prompt tuning and transformer-based fusion to accurately classify multiple weather conditions and environmental attributes from images. The model achieves state-of-the-art performance on transient weather recognition and multi-label attribute prediction tasks.

## Model weights

Download the trained model [[**weights**](https://drive.google.com/drive/folders/1ssEzBSuPi32BpNvbcx32K1X61Dek7agk?usp=drive_link
)] place it under the main directory in folder weights

## Jupyter Notebooks

This repository includes several analytical and visualization notebooks for understanding model behavior and dataset characteristics:

### 1. **Attention Visualization.ipynb**
Visualizes and compares attention mechanisms across the model. Specifically compares:
- **Region-aware attention**: Attention patterns with spatial constraints
- **Standard attention**: Full transformer attention without restrictions

This notebook is useful for understanding how the model focuses on different image regions when making predictions.

**Key visualizations:**
- Side-by-side comparison of region-aware vs standard attention heatmaps
- Attention rollout across transformer layers
- Attribute-specific attention maps at 224×224 resolution

### 2. **test_error_analysis_transient.ipynb**
Comprehensive error analysis on the transient weather dataset. Evaluates model predictions across multiple weather classes with class-specific thresholds (0.42-0.51).

**Analysis includes:**
- Scatter plots showing prediction distributions with quadrant labeling (TP/TN/FP/FN)
- Residual analysis comparing predicted vs actual values
- Individual error case visualization with error type annotations
- Comprehensive 4×6 grid (rows: error types, columns: weather classes)

**Outputs:** Identifies systematic prediction errors and class-specific failure modes.

### 3. **test_error_analysis_mlw.ipynb**
Error analysis specific to the multi-label weather (MLW) dataset. Provides similar analysis framework as the transient dataset but applied to different weather attribute combinations.

### 4. **mlw_dataset_visualization.ipynb**
Exploratory data analysis of the multi-label weather dataset focusing on:
- **Conditional probabilities**: P(Y|X) for all weather attribute pairs
- **Co-occurrence patterns**: Which weather conditions frequently appear together
- **Label dependencies**: Statistical relationships between weather labels

**Key findings:** Reveals weather attribute correlations and dependency structures useful for understanding label relationships.

### 5. **transient_dataset_visualization.ipynb**
Visualization of the transient weather dataset organized by monitoring stations. Displays:
- Images organized in a 3×5 grid (3 monitoring stations × 5 samples per station)
- Weather condition labels overlaid on images
- Binary weather classifications (Sunny, Cloudy, Foggy, Snowy, Moist, Rainy)

**Purpose:** Provides qualitative understanding of dataset diversity across different geographical stations and weather conditions.

## Datasets

### Transient Weather Recognition Dataset

The transient weather dataset contains images captured across multiple monitoring stations with weather attribute labels.

**Citation and Download:**
- Paper: Laffont, Pierre-Yves, et al. "Transient attributes for high-level understanding and editing of outdoor scenes." ACM Transactions on graphics (TOG) 33.4 (2014): 1-11.
- Access: http://transattr.cs.brown.edu/
- Location in repo: `dataset/transient/`

### Multi-Label Weather (MLW) Recognition Dataset

The MLW dataset is designed for multi-label weather classification with complex label dependencies and co-occurrence patterns.

**Citation and Download:**
- Paper: Zhao, Bin, et al. "A CNN–RNN architecture for multi-label weather recognition." Neurocomputing 322 (2018): 47-57.
- Access: https://github.com/wzgwzg/Multi-Label-Weather-Recognition
- Location in repo: `dataset/MLW/`

## Requirements

```
Python 3.9.16
PyTorch 1.12.1+
torchvision 0.13.1+
PIL (Pillow)
NumPy
Pandas
Matplotlib
SciPy
OpenCV
ftfy
regex
```
* The pre-trained weight file is needed:
  [[**jx_vit_base_p16_224-80ecf9dd.pth**](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)] Download it and place it under the main directory

### Installation

# Install dependencies
pip install -r requirements.txt

## Usage
We use single RTX A6000 48G GPU for training and evaluation.

### Training

```bash
python train.py <DATASET> [--options]
```

Example:
```bash
python train.py transient --use_textprompt --use_div --use_vismask --use_GL --use_mm_former --mm_layers 2
```

### Testing

```bash
python test_example.py <DATASET> --checkpoint --dir <checkpoint_dir> [--options]
```

### Configuration Parameters

| Parameter | Description |
|:----------|:-----------|
| `use_div` | Use regional splits for spatial attention |
| `use_vismask` | Use visual mask for region-aware attention |
| `use_GL` | Use global localized image text aggregation |
| `use_textprompt` | Use text prompt tuning |
| `use_mm_former` | Use multimodal Transformer for feature fusion |
| `vis_prompt` | Number of visual prompts |
| `text_prompt` | Number of text prompts |
| `mm_layers` | Number of Transformer layers|


## Model Architecture

CLIMAT combines:
- **CLIP backbone**: Pre-trained vision-language model for feature extraction
- **Prompt tuning**: Learnable prompt vectors for efficient adaptation
- **Multimodal Transformer**: Fusion of visual and textual features
- **Region-aware attention**: Spatial constraints for focused classification

MM-former trainable params: 1193490 || prompt trainable params: 1398797
trainable params: 2592287 || all params: 444378400 || trainable%: 0.583351260997
The model achieves efficient fine-tuning by only adjusting ~0.6% of parameters (prompts and classification heads) while keeping the CLIP encoder and fusion Transformer fixed.

## Notebooks Execution Guide

To run the analytical notebooks:

1. **Prepare data**: Ensure datasets are downloaded and placed in `dataset/` directory
2. **Train/evaluate model**: Run `train.py` to generate predictions and checkpoints
3. **Open notebooks**: Launch Jupyter Lab/Notebook
   ```bash
   jupyter lab
   ```
4. **Run**: Execute notebooks for full analysis:
   - `mlw_dataset_visualization.ipynb` (understand dataset structure)
   - `transient_dataset_visualization.ipynb` (visualize samples)
   - `test_error_analysis.ipynb` (evaluate predictions)
   - `Attention Visualization.ipynb` (analyze model mechanisms)

## Reproducibility

All notebooks use fixed random seeds (`random_state=42`) for reproducible results:
- Dataset sampling
- Attention visualization rollout computation

<!-- ## Citation

If you use CLIMAT in your research, please cite:

```bibtex
@article{climat2024,
  title={Climate/Weather Attribute Recognition via CLIP-based Vision-Language Fusion},
  author={[Your Author Names]},
  journal={[Your Journal]},
  year={2024}
}
``` -->

## Foundation

This repository builds upon the [PromptPAR](https://github.com/Event-AHU/OpenPAR) framework for pedestrian attribute recognition. The region-aware prompt tuning technique and multimodal fusion architecture from PromptPAR have been adapted for weather and climate attribute recognition tasks.

**PromptPAR Attribution:**
- Original paper: Wang, Xiao, et al. "Pedestrian attribute recognition via CLIP-based prompt vision-language fusion." IEEE Transactions on Circuits and Systems for Video Technology 35.1 (2024): 148-161.
- Authors: Xiao Wang, Jiandong Jin, Chenglong Li*, Jin Tang, Cheng Zhang, Wei Wang
- Repository: https://github.com/Event-AHU/OpenPAR

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) - Vision-language pre-training foundation
- [PromptPAR](https://github.com/Event-AHU/OpenPAR) - Region-aware prompt tuning approach
- Dataset contributors and institutional partners

