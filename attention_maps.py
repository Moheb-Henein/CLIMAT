"""Fusion attention maps for the same images with and without the region-aware module.

    python attention_maps.py MLW --with_regions paper/full_seed42 --without_regions paper/no_region_aware_seed42

Each map is an attention rollout over the fusion Transformer blocks, from one label's text token to the
image patches. Both models get exactly the same images. The images are fixed below, so that none is
chosen by how its map looks.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from clip import clip
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from models.base_block import TransformerClassifier
from tools.utils import load_trained_state
from train import set_trainable

# Two test images per label (positions in the MLW test split): sunny, cloudy, foggy, rainy, snowy
IMAGES = [(1522, 582), (1571, 401), (1929, 266), (1814, 140), (684, 966)]


def rollout(blocks, labels, discard=0.9):
    """[labels, patches] rollout. The weakest attention of every token is dropped before accumulating."""
    size = blocks[0].shape[-1]
    result = torch.eye(size)
    for attention in blocks:
        fused = attention.float().mean(0)
        weakest = fused.topk(int(size * discard), dim=-1, largest=False).indices
        fused = fused.scatter(-1, weakest, 0) + torch.eye(size)
        result = fused / fused.sum(-1, keepdim=True) @ result
    return result[:labels, -256:]


def model_maps(dataset, experiment, positions):
    checkpoint = torch.load(os.path.join("logs", dataset, experiment, "best_model.pth"), map_location="cpu", weights_only=True)
    args = argparse.Namespace(**checkpoint["args"])
    data = MultiModalAttrDataset(args=args, split="test", transform=get_transform(args)[1], testing=True)
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device="cuda", attr_num=data.attr_num)
    model = TransformerClassifier(args, clip_model, data.attr_num, data.attributes).cuda().eval()
    set_trainable(clip_model, args.clip_update_parameters)
    model.load_state_dict(checkpoint["model_state_dict"])
    load_trained_state(clip_model, checkpoint["clip_model"])
    maps, scores = {}, {}
    with torch.no_grad():
        for position in positions:
            logits, _, attention = model(data[position][0][None].cuda(), clip_model)
            maps[position] = rollout([block[0].cpu() for block in attention], data.attr_num)
            scores[position] = torch.sigmoid(logits[0]).cpu()
    return maps, scores, data


def draw(axis, image, patches=None):
    axis.imshow(image)
    if patches is not None:
        grid = (patches / patches.max()).reshape(1, 1, 16, 16)
        heat = torch.nn.functional.interpolate(grid, size=(224, 224), mode="bicubic", align_corners=False)[0, 0].numpy()
        axis.imshow(np.ma.masked_less(heat, 0.2), cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axis.set_xticks([])
    axis.set_yticks([])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["MLW"])
    parser.add_argument("--with_regions", required=True)
    parser.add_argument("--without_regions", required=True)
    parser.add_argument("--output", default="figures/attention_retrained")
    options = parser.parse_args()
    positions = [position for pair in IMAGES for position in pair]
    without, without_scores, data = model_maps(options.dataset, options.without_regions, positions)
    with_, with_scores, _ = model_maps(options.dataset, options.with_regions, positions)

    figure, axes = plt.subplots(5, 6, figsize=(18, 15.5), constrained_layout=True)
    for label, pair in enumerate(IMAGES):
        for column, position in enumerate(pair):
            image = data.load_image_by_name(data.img_id[position]).resize((224, 224), Image.BICUBIC)
            cells = axes[label, 3 * column:3 * column + 3]
            for axis, title, maps in zip(cells, ("Original", "Not Region-Aware", "Region-Aware"), (None, without, with_)):
                draw(axis, image, None if maps is None else maps[position][label])
                axis.set_xlabel(title, fontsize=20, fontweight="bold")
            print(f"{data.attr_name[label]} {data.img_id[position]}: true {data.label[position][label]:.0f}, probability "
                  f"without regions {without_scores[position][label]:.3f}, with regions {with_scores[position][label]:.3f}")
        axes[label, 0].set_ylabel(data.attr_name[label], fontsize=20, fontweight="bold")
    os.makedirs(options.output, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(os.path.join(options.output, f"attention_{options.dataset}.{extension}"), dpi=300)
    np.savez_compressed(os.path.join(options.output, f"attention_{options.dataset}.npz"), positions=positions,
                        without_regions=torch.stack([without[p] for p in positions]).numpy(),
                        with_regions=torch.stack([with_[p] for p in positions]).numpy())


if __name__ == "__main__":
    main()
