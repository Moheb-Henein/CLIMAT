"""Grid of test predictions: rows TP, TN, FP and FN, one column per label.

    python prediction_grid.py transient --experiment paper/full_seed42

Predictions are the saved ones of the test run (threshold 0.5; three crops per image on Transient).
Images are drawn whole, without padding or cropping. An image of the first version of the figure stays if
it is in the test split and its cell is still right. Every other cell, column by column and from TP to
FN, gets the first image in test-split order that belongs there and is not used yet. On Transient it must
also come from a camera that is not in the grid yet, because the split is sorted by camera. None is
chosen by how it looks.
"""
import argparse
import csv
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROWS = ["TP", "TN", "FP", "FN"]
SPLITS = {"transient": ("dataset/transient/transient_reg.pkl", ["Sunny", "Cloudy", "Foggy", "Snowy", "Moist", "Rainy"]),
          "MLW": ("dataset/MLW/mlw.pkl", ["Sunny", "Cloudy", "Foggy", "Rainy", "Snowy"])}
# First version of the figure, one line per label (TP, TN, FP, FN)
OLD = {"transient": [
    ["00010430/20130322_065528", "00000270/34", "00019000/62", "00001048/20120720_094005"],
    ["00018964/20120709_201710", "00016761/101", "00018071/20120225_210851", "00018965/20120603_071803"],
    ["00019920/20120816_005719", "00023947/20130106_142709", "90000002/24", "00018769/20121205_053531"],
    ["00010302/20110311_061924", "00018897/20120412_114107", "00019827/20130111_170600", "00015822/20120915_194728"],
    ["90000014/62", "00018118/20120623_155531", "00019000/145", "00018071/20120223_003851"],
    ["00008402/20121026_151111", "00000325/36", "00011616/20121027_072136", "00000441/21"]],
       "MLW": [
    ["weather_00020", "weather_15853", "weather_03742", "weather_13714"],
    ["weather_15689", "weather_15094", "weather_15545", "weather_05277"],
    ["weather_12807", "weather_19334", "weather_03545", "weather_12281"],
    ["weather_16970", "weather_17246", "weather_09403", "weather_13203"],
    ["weather_11250", "weather_07577", "weather_15485", "weather_08591"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(SPLITS))
    parser.add_argument("--experiment", default="paper/full_seed42")
    parser.add_argument("--output", default="figures/prediction_grids")
    options = parser.parse_args()
    path, labels = SPLITS[options.dataset]
    with open(path, "rb") as file:
        data = pickle.load(file)
    test = data.partition["test"]
    test = np.ravel(test[0] if isinstance(test, list) else test).astype(int)
    names = [str(data.image_name[index]) for index in test]
    root = data.root if os.path.isdir(data.root) else os.path.join("dataset", data.root.split("/dataset/")[-1])
    saved = np.load(os.path.join("logs", options.dataset, options.experiment, "test_predictions.npz"))
    assert np.allclose(saved["target"], data.label[test])
    true, predicted = saved["target"] > 0.5, saved["probability"] >= 0.5
    cell = {"TP": predicted & true, "TN": ~predicted & ~true, "FP": predicted & ~true, "FN": ~predicted & true}
    camera = (lambda name: name.split("/")[0]) if options.dataset == "transient" else (lambda name: name)

    cells = [(label, row) for label in range(len(labels)) for row in range(4)]
    old = {(label, row): OLD[options.dataset][label][row] + ".jpg" for label, row in cells} 
    chosen = {key: names.index(name) for key, name in old.items()
              if name in names and cell[ROWS[key[1]]][names.index(name), key[0]]}
    kept = set(chosen)
    for label, row in cells:
        if (label, row) in chosen:
            continue
        used = {camera(names[index]) for index in chosen.values()}
        candidates = [index for index in np.flatnonzero(cell[ROWS[row]][:, label]) if camera(names[index]) not in used]
        if candidates:
            chosen[label, row] = int(candidates[0])
        else:
            print(f"No example for {labels[label]} {ROWS[row]}")

    sizes = {key: Image.open(os.path.join(root, names[index])).size for key, index in chosen.items()}
    tallest = max(height / width for width, height in sizes.values())
    figure, axes = plt.subplots(4, len(labels), figsize=(3.2 * len(labels) + 0.6, 4 * 3.2 * tallest + 0.6), constrained_layout=True)
    records = []
    for label, row in cells:
        axis = axes[row, label]
        axis.set_xticks([])
        axis.set_yticks([])
        if row == 0:
            axis.set_title(" ", fontsize=20)  # keeps the room for the column titles
        if label == 0:
            axis.set_ylabel(ROWS[row], fontsize=20, fontweight="bold", rotation=0, labelpad=26, va="center")
        if (label, row) not in chosen:
            axis.set_axis_off()
            records.append([labels[label], ROWS[row], "no example", old[label, row], "", "", "", "", ""])
            continue
        index = chosen[label, row]
        axis.imshow(Image.open(os.path.join(root, names[index])).convert("RGB"))
        for kind, color, x, y, horizontal, vertical in (("TP", "green", 0.02, 0.98, "left", "top"), ("FN", "blue", 0.98, 0.98, "right", "top"),
                                                        ("FP", "red", 0.02, 0.02, "left", "bottom")):
            members = np.asarray(labels)[cell[kind][index]]
            if len(members):
                axis.text(x, y, "\n".join([kind + ":", *members]), color=color, fontsize=11, fontweight="bold", ha=horizontal, va=vertical,
                          transform=axis.transAxes, bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
        before = old[label, row]
        reason = "" if (label, row) in kept else "not in the test split" if before not in names else "the prediction changed"
        records.append([labels[label], ROWS[row], "kept" if (label, row) in kept else "replaced", before, reason, names[index],
                        f"{saved['probability'][index, label]:.3f}", f"{saved['target'][index, label]:.3f}",
                        "; ".join(f"{kind}: {', '.join(np.asarray(labels)[cell[kind][index]])}" for kind in ("TP", "FN", "FP") if cell[kind][index].any())])

    # Column titles share one height, although the images differ in shape
    figure.canvas.draw()
    figure.set_layout_engine("none")
    boxes = [axis.get_position() for axis in axes[0]]
    for label, box in enumerate(boxes):
        figure.text((box.x0 + box.x1) / 2, max(b.y1 for b in boxes) + 0.008, labels[label], fontsize=20, fontweight="bold", ha="center", va="bottom")

    os.makedirs(options.output, exist_ok=True)
    name = os.path.join(options.output, f"{options.dataset.lower()}_test_grid_retrained")
    for extension in ("png", "pdf"):
        figure.savefig(f"{name}.{extension}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    with open(f"{name}_images.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "cell", "status", "image in first version", "reason", "image now", "probability", "annotation", "shown on image"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
