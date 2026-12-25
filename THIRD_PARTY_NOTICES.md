# Third-party code

CLIMAT is released under the MIT licence (see `LICENSE`). It includes code from the projects below, which keeps its original licence.

| Files | Source | Licence |
|:--|:--|:--|
| Overall framework (`models/`, `loss/`, `tools/`, `dataset/`, training loop) | [OpenPAR / PromptPAR](https://github.com/Event-AHU/OpenPAR), Copyright (c) 2023 Event-AHU | [MIT](third_party_licenses/OpenPAR-MIT.txt) |
| `clip/` (modified) | [OpenAI CLIP](https://github.com/openai/CLIP), Copyright (c) 2021 OpenAI | [MIT](third_party_licenses/CLIP-MIT.txt) |
| `models/vit.py`, `solver/cosine_lr.py`, `solver/scheduler.py`, `solver/scheduler_factory.py` (modified) | [pytorch-image-models](https://github.com/huggingface/pytorch-image-models), Copyright 2020 Ross Wightman | [Apache-2.0](third_party_licenses/Apache-2.0.txt) |
| `log_untils.py` (modified) | [iBOT](https://github.com/bytedance/ibot) `utils.py`, Copyright (c) ByteDance, Inc. and its affiliates; based on [DETR](https://github.com/facebookresearch/detr) utilities | [Apache-2.0](third_party_licenses/Apache-2.0.txt) |

Datasets and pretrained weights are not covered by the CLIMAT licence. Check the terms of each source before you reuse them.
