"""Inference time per image of a trained model, measured on one GPU that should be idle.

    python inference_time.py transient paper/full_seed42

Times the full forward pass (image encoder, text encoder and fusion) on real test images that are
already in GPU memory. Reading and resizing the image files is timed separately. Transient test images
use three crops, as in the reported results; --single_crop times only the center crop.
"""
import argparse
import os
import time

import numpy as np
import torch

from clip import clip
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from models.base_block import TransformerClassifier
from tools.utils import load_trained_state
from train import set_trainable


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["transient", "MLW"])
    parser.add_argument("experiment")
    parser.add_argument("--images", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--single_crop", action="store_true")
    options = parser.parse_args()
    path = os.path.join("logs", options.dataset, options.experiment, "best_model.pth")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**checkpoint["args"])
    data = MultiModalAttrDataset(args=args, split="test", transform=get_transform(args)[1], testing=True)
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device="cuda", attr_num=data.attr_num)
    model = TransformerClassifier(args, clip_model, data.attr_num, data.attributes).cuda().eval()
    set_trainable(clip_model, args.clip_update_parameters)
    model.load_state_dict(checkpoint["model_state_dict"])
    load_trained_state(clip_model, checkpoint["clip_model"])

    images, reading = [], []
    for index in range(options.images):
        start = time.perf_counter()
        image = data[index][0]
        reading.append(time.perf_counter() - start)
        image = image if image.dim() == 4 else image[None]  # [crops, 3, 224, 224]
        images.append(image[image.shape[0] // 2][None] if options.single_crop else image)
    batches = [torch.cat(images[i:i + options.batch]) for i in range(0, options.images - options.batch + 1, options.batch)]
    times = []
    with torch.no_grad():
        for batch in batches[:1] * 20 + batches:  # the first 20 are warm-up
            batch = batch.cuda()
            torch.cuda.synchronize()
            start = time.perf_counter()
            torch.sigmoid(model(batch, clip_model)[0])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    times = 1000 * np.array(times[20:]) / options.batch
    print(f"{options.dataset} {options.experiment} on {torch.cuda.get_device_name()}: {images[0].shape[0]} crop(s) per image, "
          f"batch of {options.batch} image(s), {len(times) * options.batch} images")
    print(f"  model: mean {times.mean():.2f} ms per image, standard deviation {times.std():.2f}, median {np.median(times):.2f}")
    print(f"  reading and resizing one image on the CPU: mean {1000 * np.mean(reading):.2f} ms")


if __name__ == "__main__":
    main()
