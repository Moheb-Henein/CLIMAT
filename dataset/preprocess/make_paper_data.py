"""Build the label files of the paper from the original annotations and the split lists in dataset/splits.

    python dataset/preprocess/make_paper_data.py transient
    python dataset/preprocess/make_paper_data.py MLW

Needs dataset/transient/annotations/annotations.tsv and attributes.txt, or dataset/MLW/train.txt and test.txt.
"""
import argparse
import os
import pickle

import numpy as np
from easydict import EasyDict

DATASET_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETTINGS = {
    'transient': dict(
        file='transient_reg.pkl', images='aligned_images/imageAlignedLD', description='TransientAttributes',
        attr_name=['sunny', 'clouds', 'fog', 'snow', 'moist', 'rain'],
        words=['sunny', 'cloudy', 'foggy', 'snowy', 'moist', 'rainy']),
    'MLW': dict(
        file='mlw.pkl', images='imgs', description='Multi-Label-Weather-Recognition',
        attr_name=['Sunny', 'Cloudy', 'Foggy', 'Rainy', 'Snowy'],
        words=['sunny', 'cloudy', 'foggy', 'rainy', 'snowy']),
}


def read_labels(name, folder, attr_name):
    """Return {image name: label values}."""
    labels = {}
    if name == 'transient':
        with open(os.path.join(folder, 'annotations', 'attributes.txt')) as f:
            columns = [line.strip() for line in f if line.strip()]
        keep = [columns.index(a) for a in attr_name]
        with open(os.path.join(folder, 'annotations', 'annotations.tsv')) as f:
            for line in f:
                image, *cells = line.rstrip('\n').split('\t')
                labels[image] = [np.float32(cells[k].split(',')[0]) for k in keep]
    else:
        for part in ('train.txt', 'test.txt'):
            with open(os.path.join(folder, part)) as f:
                for line in f:
                    if line.strip():
                        image, *values = line.split()
                        labels[image] = [float(v) for v in values]
    return labels


def build(name, output=None):
    s = SETTINGS[name]
    folder = os.path.join(DATASET_DIR, name)
    output = output or os.path.join(folder, s['file'])
    if os.path.exists(output):
        raise SystemExit(f'{output} already exists, nothing was changed')
    labels = read_labels(name, folder, s['attr_name'])

    data = EasyDict(description=s['description'], root=os.path.join(folder, s['images']), attr_name=s['attr_name'])
    data.attributes = [f'The weather is {w}' for w in s['words']]
    data.image_name, data.partition = [], EasyDict()
    for split in ('train', 'val', 'test'):
        with open(os.path.join(DATASET_DIR, 'splits', f'{name}_{split}.txt')) as f:
            images = f.read().split()
        start = len(data.image_name)
        data.image_name += images
        data.partition[split] = np.arange(start, start + len(images))
    data.partition.trainval = np.concatenate([data.partition.train, data.partition.val])
    data.label = np.array([labels[i] for i in data.image_name], dtype=float)
    if name == 'transient':
        cameras = [i.split('/')[0] for i in data.image_name]
        data.stationary_idx = np.array([sorted(set(cameras)).index(c) for c in cameras])
    data.weight_train = data.label[data.partition.train].mean(axis=0).astype(np.float32)
    data.weight_trainval = data.label[data.partition.trainval].mean(axis=0).astype(np.float32)

    with open(output, 'wb') as f:
        pickle.dump(data, f)
    print(output, {k: len(v) for k, v in data.partition.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=SETTINGS)
    parser.add_argument('--output', help='write to this file instead')
    args = parser.parse_args()
    build(args.dataset, args.output)
