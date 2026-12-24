"""Attention maps for one false positive and one false negative per label on the MLW test set.

    python error_maps.py --experiment paper/full_seed42

The images of the first version of this figure are listed below. An image is kept if the model still makes
that error on it. Otherwise the first test image, by file name, with the same error on the same label
takes its place, so that none is chosen by how it looks.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from attention_maps import draw, model_maps

# (false positive, false negative) for sunny, cloudy, foggy, rainy, snowy
IMAGES = [("weather_10294.jpg", "weather_14942.jpg"), ("weather_15184.jpg", "weather_14902.jpg"),
          ("weather_03545.jpg", "weather_08620.jpg"), ("weather_03279.jpg", "weather_00246.jpg"),
          ("weather_13399.jpg", "weather_11168.jpg")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="paper/full_seed42")
    parser.add_argument("--output", default="figures/attention_retrained")
    options = parser.parse_args()
    saved = np.load(os.path.join("logs", "MLW", options.experiment, "test_predictions.npz"))
    true, predicted = saved["target"] > 0.5, saved["probability"] >= 0.5
    _, _, data = model_maps("MLW", options.experiment, [])
    names = [str(name) for name in data.img_id]
    assert (np.asarray(data.label) > 0.5).tolist() == true.tolist()

    chosen = []
    for label, pair in enumerate(IMAGES):
        for kind, name in zip(("false positive", "false negative"), pair):
            errors = predicted[:, label] & ~true[:, label] if kind == "false positive" else ~predicted[:, label] & true[:, label]
            position = names.index(name)
            if not errors[position]:
                position = min(np.flatnonzero(errors), key=lambda index: names[index])
            chosen.append(int(position))
            listed = lambda row: ", ".join(np.asarray(data.attr_name)[row])
            print(f"{data.attr_name[label]} {kind}: {'kept' if names[position] == name else 'replaced ' + name + ' by'} "
                  f"{names[position]}; true: {listed(true[position])}; predicted: {listed(predicted[position])}; "
                  f"probability {saved['probability'][position, label]:.3f}")
    maps, scores, _ = model_maps("MLW", options.experiment, chosen)

    figure, axes = plt.subplots(5, 4, figsize=(12, 15.5), constrained_layout=True)
    for index, position in enumerate(chosen):
        label, side = divmod(index, 2)
        assert np.abs(scores[position].numpy() - saved["probability"][position]).max() < 0.05
        image = data.load_image_by_name(data.img_id[position]).resize((224, 224), Image.BICUBIC)
        cells = axes[label, 2 * side:2 * side + 2]
        draw(cells[0], image)
        draw(cells[1], image, maps[position][label])
        groups = [("TP", true[position] & predicted[position], "green", 0.03, 0.97, "left", "top"),
                  ("FN", true[position] & ~predicted[position], "blue", 0.97, 0.97, "right", "top"),
                  ("FP", ~true[position] & predicted[position], "red", 0.03, 0.03, "left", "bottom")]
        for kind, members, color, x, y, horizontal, vertical in groups:
            if members.any():
                cells[0].text(x, y, "\n".join([kind + ":", *np.asarray(data.attr_name)[members]]), color=color, fontsize=13,
                              fontweight="bold", ha=horizontal, va=vertical, transform=cells[0].transAxes,
                              bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
    for side, title in enumerate(("False Positives", "False Negatives")):
        axes[0, 2 * side].set_title(title, fontsize=20, fontweight="bold", loc="left")
    for label in range(5):
        axes[label, 0].set_ylabel(data.attr_name[label], fontsize=20, fontweight="bold")
    os.makedirs(options.output, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(os.path.join(options.output, f"errors_MLW.{extension}"), dpi=300)
    np.savez_compressed(os.path.join(options.output, "errors_MLW.npz"), names=[names[p] for p in chosen],
                        maps=np.stack([maps[p].numpy() for p in chosen]))


if __name__ == "__main__":
    main()
