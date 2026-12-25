# Third-party code

CLIMAT is released under the MIT licence (see `LICENSE`). It includes code from the projects below, which keeps its original licence.

| Files | Source | Licence |
|:--|:--|:--|
| Overall framework (`models/`, `loss/`, `tools/`, `dataset/`, training loop) | [OpenPAR / PromptPAR](https://github.com/Event-AHU/OpenPAR), Copyright (c) 2023 Event-AHU | [MIT](third_party_licenses/OpenPAR-MIT.txt) |
| `clip/` (modified) | [OpenAI CLIP](https://github.com/openai/CLIP), Copyright (c) 2021 OpenAI | [MIT](third_party_licenses/CLIP-MIT.txt) |
| `models/vit.py`, `solver/cosine_lr.py`, `solver/scheduler.py`, `solver/scheduler_factory.py` (modified) | [pytorch-image-models](https://github.com/huggingface/pytorch-image-models), Copyright 2020 Ross Wightman | [Apache-2.0](third_party_licenses/Apache-2.0.txt) |
| `log_untils.py` (modified) | [iBOT](https://github.com/bytedance/ibot) `utils.py`, Copyright (c) ByteDance, Inc. and its affiliates; based on [DETR](https://github.com/facebookresearch/detr) utilities | [Apache-2.0](third_party_licenses/Apache-2.0.txt) |

Datasets and pretrained weights are not covered by the CLIMAT licence. Check the terms of each source before you reuse them.

## Files that are only in the git history

The first commits of this repository contain files that the current code does not include or use. The CLIMAT licence does not cover them. They keep the terms below.

| Files | Source | Licence |
|:--|:--|:--|
| `core/` | [perception_models](https://github.com/facebookresearch/perception_models), Copyright (c) Meta Platforms, Inc. and affiliates | [Apache-2.0](third_party_licenses/Apache-2.0.txt), except the next two rows |
| `core/metrics.py`, `core/profiling.py` | Same | [Llama 2 Community License](third_party_licenses/Llama-2.txt), [notice](third_party_licenses/Llama-NOTICE.txt) |
| `core/tests/llama3_tokenizer_test.py` | Same. Built with Meta Llama 3 | [Meta Llama 3 Community License](third_party_licenses/Llama-3.txt), [notice](third_party_licenses/Llama-NOTICE.txt) |
| `open_clip/` | [DA-CLIP](https://github.com/Algolzw/daclip-uir), Copyright (c) 2023 Ziwei Luo, based on [OpenCLIP](https://github.com/mlfoundations/open_clip) | [MIT](third_party_licenses/DA-CLIP-MIT.txt), [MIT](third_party_licenses/OpenCLIP-MIT.txt) |
| `utils/` | [Visual Prompt Tuning](https://github.com/KMnP/vpt) (one file modified) | [CC BY-NC 4.0](third_party_licenses/VPT-CC-BY-NC-4.0.txt), noncommercial use only |
| `solver/lr_scheduler.py` | [reid-strong-baseline](https://github.com/michuanhaohao/reid-strong-baseline) | [MIT](third_party_licenses/reid-strong-baseline-MIT.txt) |
| Photos in the saved outputs of the notebooks | [Transient Attributes](http://transattr.cs.brown.edu/) (Laffont et al., 2014) and [Multi-Label Weather](https://github.com/wzgwzg/Multi-Label-Weather-Recognition) (Zhao et al., 2018) | Terms of each dataset |
