# CLIMAT: Climate/Weather Attribute Recognition Model

<div align="center">
 
 **Vision-Language Model for Multi-Label Weather and Attribute Classification**
 
 ------
 
</div>

## Overview

CLIMAT is a vision-language model for multi-label weather and attribute recognition. It leverages CLIP (Contrastive Language-Image Pre-training) combined with prompt tuning and transformer-based fusion to accurately classify multiple weather conditions and environmental attributes from images. The model achieves state-of-the-art performance on transient weather recognition and multi-label attribute prediction tasks.

## Project Structure

```
├── Attention Visualization.ipynb          # Attention mechanism visualization and comparison
├── test_error_analysis.ipynb              # Error analysis on transient weather dataset
├── test_error_analysis_mlw.ipynb          # Error analysis on multi-label weather dataset
├── mlw_dataset_visualization.ipynb        # EDA of multi-label weather dataset
├── transient_dataset_visualization.ipynb  # Transient weather dataset exploration
├── train.py                               # Training script
├── config.py                              # Configuration management
├── batch_engine.py                        # Batch processing engine
├── dataset/                               # Dataset directory
├── models/                                # Model architectures
├── core/                                  # Core utilities and components
└── solver/                                # Optimization and learning rate scheduling
```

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

### 2. **test_error_analysis.ipynb**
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
- **Venn diagrams**: Visual representation of label overlaps
- **UpSet plots**: Multi-condition co-occurrence analysis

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
- Paper: [Reference your transient weather dataset paper]
- Access: Available upon request or through your institutional data portal
- Location in repo: `dataset/transient/`

**Dataset characteristics:**
- Images from multiple monitoring stations
- Binary labels for weather conditions: Sunny, Cloudy, Foggy, Snowy, Moist, Rainy
- Continuous confidence scores (thresholded at ≥0.5 for binary labels)
- Includes aligned and preprocessed image data

### Multi-Label Weather (MLW) Recognition Dataset

The MLW dataset is designed for multi-label weather classification with complex label dependencies and co-occurrence patterns.

**Citation and Download:**
- Paper: [Reference your MLW dataset paper]
- Access: Available upon request or through your institutional data portal
- Location in repo: `dataset/MLW/`

**Dataset characteristics:**
- Multi-label weather annotations (multiple conditions per image)
- Continuous confidence scores for each label
- Comprehensive attribute diversity
- Includes train/test splits and statistical metadata

**Key statistics:**
- Label co-occurrence analysis in `mlw_dataset_visualization.ipynb`
- Conditional probability distributions between weather pairs
- Venn diagram analysis showing label overlaps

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

### Installation

```bash
# Create virtual environment
python -m venv climat_env
source climat_env/bin/activate  # On Windows: climat_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py <DATASET> [--options]
```

Example:
```bash
python train.py PETA --use_textprompt --use_div --use_vismask --use_GL --use_mm_former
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

## Model Architecture

CLIMAT combines:
- **CLIP backbone**: Pre-trained vision-language model for feature extraction
- **Prompt tuning**: Learnable prompt vectors for efficient adaptation
- **Multimodal Transformer**: Fusion of visual and textual features
- **Region-aware attention**: Spatial constraints for focused classification

The model achieves efficient fine-tuning by only adjusting ~0.75% of parameters (prompts and classification heads) while keeping the CLIP encoder and fusion Transformer fixed.

## Notebooks Execution Guide

To run the analytical notebooks:

1. **Prepare data**: Ensure datasets are downloaded and placed in `dataset/` directory
2. **Train/evaluate model**: Run `train.py` to generate predictions and checkpoints
3. **Open notebooks**: Launch Jupyter Lab/Notebook
   ```bash
   jupyter lab
   ```
4. **Run in order**: Execute notebooks in this sequence for full analysis:
   - `mlw_dataset_visualization.ipynb` (understand dataset structure)
   - `transient_dataset_visualization.ipynb` (visualize samples)
   - `test_error_analysis.ipynb` (evaluate predictions)
   - `Attention Visualization.ipynb` (analyze model mechanisms)

## Reproducibility

All notebooks use fixed random seeds (`random_state=42`) for reproducible results:
- Dataset sampling
- Station selection (3 stations selected from all available)
- Attention visualization rollout computation

## Citation

If you use CLIMAT in your research, please cite:

```bibtex
@article{climat2024,
  title={Climate/Weather Attribute Recognition via CLIP-based Vision-Language Fusion},
  author={[Your Author Names]},
  journal={[Your Journal]},
  year={2024}
}
```

## Foundation

This repository builds upon the [PromptPAR](https://github.com/Event-AHU/OpenPAR) framework for pedestrian attribute recognition. The region-aware prompt tuning technique and multimodal fusion architecture from PromptPAR have been adapted for weather and climate attribute recognition tasks.

**PromptPAR Attribution:**
- Original paper: [Pedestrian Attribute Recognition via CLIP based Vision-Language Fusion with Prompt Tuning]
- Authors: Xiao Wang, Jiandong Jin, Chenglong Li*, Jin Tang, Cheng Zhang, Wei Wang
- Repository: https://github.com/Event-AHU/OpenPAR

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) - Vision-language pre-training foundation
- [PromptPAR](https://github.com/Event-AHU/OpenPAR) - Region-aware prompt tuning approach
- Dataset contributors and institutional partners

## License

[Add your license information here]

## Contact

For questions or issues, please open an issue on the repository or contact the maintainers.
