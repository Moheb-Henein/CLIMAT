# CLIMAT

**CLIP-based Localized Intercorrelated Multilabel Atmospheric Transformer**: multi-label weather recognition from outdoor images.

CLIMAT adapts a frozen CLIP ViT-L/14 with learnable prompts. Region tokens each look at one horizontal band of the image, text prompts adapt the label descriptions, and a small Transformer fuses both before one classifier per label.

| Part | What it does |
|:--|:--|
| Visual prompts | 50 learnable tokens, added once before the first layer of the image encoder |
| Region-aware attention | 4 horizontal regions, each with its own class token and prompts, limited to its own band. Neighboring bands share two patch rows |
| Text prompts | 16 learnable tokens per label in every layer of the text encoder |
| Fusion Transformer | The last two blocks of an ImageNet ViT-B/16 over text and image tokens |
| Training objective | Classification loss + 0.5 × the same loss on the image-text similarity |

About 2.6% of the parameters are trained.

## Setup

Tested with Python 3.12, PyTorch 2.10 and an NVIDIA RTX A6000. Training at batch size 128 needs about 30 GB of GPU memory.

```bash
pip install -r requirements.txt
wget https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth
```

Keep the ViT file in the main folder. CLIP downloads its own weights on first use.

## Data

| Dataset | Labels | Train / val / test | Source |
|:--|:--|:--|:--|
| Transient Attributes | sunny, cloudy, foggy, snowy, moist, rainy (and "other" when none applies) | 5,850 / 976 / 1,745 | [Laffont et al., 2014](http://transattr.cs.brown.edu/) |
| Multi-Label Weather (MLW) | sunny, cloudy, foggy, rainy, snowy | 7,004 / 996 / 2,000 | [Zhao et al., 2018](https://github.com/wzgwzg/Multi-Label-Weather-Recognition) |

```
dataset/
├── transient/
│   ├── aligned_images/imageAlignedLD/
│   └── transient_reg.pkl          # labels and splits
└── MLW/
    ├── imgs/
    └── mlw.pkl                    # labels and splits
```

`dataset/splits/` lists the images of each split in the paper. Download the images and the original annotations (`annotations/` for Transient Attributes, `train.txt` and `test.txt` for MLW), then build the two label files:

```bash
python dataset/preprocess/make_paper_data.py transient
python dataset/preprocess/make_paper_data.py MLW
```

The Transient Attributes page licenses that dataset under CC BY 4.0.

## Training

The defaults are the paper's settings for each dataset.

```bash
python train.py transient --seed 42 --experiment_name my_run
python train.py MLW --seed 42 --experiment_name my_run
```

Each run writes the log, `best_model.pth` (trained weights only), `results.json` and the test predictions to `logs/<dataset>/<experiment_name>/`. The checkpoint with the best validation CF1 is tested once, at a threshold of 0.5.

To train every model in the paper, then print the tables:

```bash
python run_paper_experiments.py --gpus 0 1
python summarize_results.py
```

The main tables use one run of the full model with seed 2026. The ablation tables use the mean over seeds 42, 123 and 605.

### Ablations

| Variant | Options |
|:--|:--|
| Without text prompts | `--no-use_textprompt` |
| Without the region-aware module | `--no-use_div --no-use_vismask` |
| Linear head instead of the fusion Transformer | `--no-use_mm_former` |
| Number of regions | `--div_num 2` (also 3, 5, 8, 16) |

## Testing

Use the same options as in training:

```bash
python test.py transient --experiment_name my_run
```

### Trained weights

The 35 models of the paper are on Zenodo: [10.5281/zenodo.25790179](https://doi.org/10.5281/zenodo.25790179).

| Models | Seeds | Used in |
|:--|:--|:--|
| Full model on Transient and MLW (`full_seed2026`) | 2026 | Main tables |
| 11 configurations, including the full model on both datasets | 42, 123, 605 | Ablation tables |

Unpack `CLIMAT_weights.zip` in the main folder, then test a model:

```bash
python test.py transient --experiment_name paper/full_seed2026
python test.py transient --experiment_name paper/div_8_seed42 --div_num 8
```

## Main options

Run `python train.py --help` for the full list.

| Option | Transient | MLW | Meaning |
|:--|:--|:--|:--|
| `--lr`, `--weight_decay` | 5e-4, 0.05 | 5e-4, 0.005 | Fusion Transformer and classifiers |
| `--clip_lr`, `--clip_weight_decay` | 1e-4, 0.01 | 1e-3, 0.005 | Prompts and region tokens |
| `--loss_type` | Boundary-weighted Smooth L1 | Asymmetric loss (ASL) | Classification loss |
| `--loss_params` | 0.5, 3.0, 0.15, 0.15 | 1.5, 1.0 | Threshold, alpha, sigma, beta; or gamma-, gamma+ |
| `--batchsize`, `--epoch`, `--early_stop` | 128, 100, 15 | 128, 100, 15 | |
| `--vis_prompt`, `--text_prompt` | 50, 16 | 50, 16 | Number of prompts |
| `--div_num`, `--overlap_row` | 4, 2 | 4, 2 | Regions, and patch rows shared by neighbors |
| `--mm_layers` | 2 | 2 | Fusion Transformer layers |
| `--alpha` | 0.5 | 0.5 | Weight of the alignment loss |

## Checks

`python tests/test_method.py` verifies the region mask for every number of regions, that all prompts are trained and change the output, that each ablation changes one part only, and that the losses equal the paper's equations.

## Baselines

```bash
python clip_zeroshot.py transient        # CLIP without training
python clip_linear_probe.py transient    # frozen CLIP and a linear classifier
python clip_coop_train.py transient      # CoOp prompt learning
```

## Figures and inference time

These scripts read the runs made by `run_paper_experiments.py`. The figures use the seed 42 models.

| Script | Content |
|:--|:--|
| `attention_maps.py`, `error_maps.py` | Fusion attention maps with and without the region-aware module |
| `prediction_grid.py` | Example predictions of every type for each class |
| `inference_time.py` | Inference time and GPU memory per image |

## Notebooks

The notebooks are saved without outputs. The last three use the seed 42 runs of `run_paper_experiments.py`.

| Notebook | Content |
|:--|:--|
| `transient_dataset_visualization.ipynb`, `mlw_dataset_visualization.ipynb` | Samples, label frequencies and co-occurrence |
| `test_error_analysis_transient.ipynb`, `test_error_analysis_mlw.ipynb` | Test errors per class |
| `Attention Visualization.ipynb` | Fusion attention maps with and without regions |

## Citation

> Henein, M. M. R., Ayyad, M., Alam, S., Mordohai, P., & Temimi, M. (2026). *CLIMAT: code and trained weights for multi-label weather recognition* (Version 1.1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25790179

## Licence and acknowledgments

CLIMAT is released under the [MIT licence](LICENSE). It builds on [PromptPAR / OpenPAR](https://github.com/Event-AHU/OpenPAR), [OpenAI CLIP](https://github.com/openai/CLIP) and [pytorch-image-models](https://github.com/huggingface/pytorch-image-models). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licences. It also lists files in the first commits that the MIT licence does not cover. The datasets keep their own terms.
