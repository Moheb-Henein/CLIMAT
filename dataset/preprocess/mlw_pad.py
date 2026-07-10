import os
# os.environ['CUDA_LAUNCH_BLOCKING'] = '3'
import numpy as np
import random
import pickle

from easydict import EasyDict
from scipy.io import loadmat

np.random.seed(0)
random.seed(0)


import os
import torch
from skimage import io, transform
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms#, utils
import pickle
from pdb import set_trace as stop
from PIL import Image
import json, string, sys
import torchvision.transforms.functional as TF
import random
import csv
# from dataloaders.data_utils import get_unk_mask_indices
import pandas as pd
from skmultilearn.model_selection import IterativeStratification






attr_words = [
    "The weather is sunny",
    "The weather is cloudy",
    "The weather is foggy",
    "The weather is rainy",
    "The weather is snowy"
    # 'a photograph of a sunny day',
    # 'a photograph of a cloudy day',
    # 'an image obscured by haze',
    # 'a photograph of a rainy day',
    # 'a photograph of a snowy landscape'
  ]

neg_attr_words = [
    "The weather is not sunny",
    "The weather is not cloudy",
    "The weather is not foggy",
    "The weather is not rainy",
    "The weather is not snowy"
    # 'a photograph of a not sunny day',
    # 'a photograph of a not cloudy day',
    # 'an image with no haze',
    # 'a photograph of a not rainy day',
    # 'a photograph of a not snowy landscape'    
]

def make_dir(path):
    if os.path.exists(path):
        pass
    else:
        os.mkdir(path)
def generate_data_description(save_dir):
    """
    create a dataset description file, which consists of images, labels
    """
    trainval_labels_df = pd.read_csv(os.path.join(save_dir, 'train.txt'),sep='\\s+',header=None)
    test_labels_df = pd.read_csv(os.path.join(save_dir, 'test.txt'),sep='\\s+',header=None)
    trainval_labels_df.columns=['path','Sunny','Cloudy','Foggy','Rainy','Snowy']
    test_labels_df.columns=['path','Sunny','Cloudy','Foggy','Rainy','Snowy']
    train_size = trainval_labels_df.shape[0]
    val_size = 0.125
    stratifier = IterativeStratification(n_splits=2, order=1, sample_distribution_per_fold=[val_size, 1.0 - val_size])
    
    # The stratifier produces indices for the splits
    train_indices, val_indices = next(stratifier.split(trainval_labels_df[['path']], trainval_labels_df[['Sunny','Cloudy','Foggy','Rainy','Snowy']]))
    # split_idx = int(0.875 * train_size)
    # print(split_idx)
    dataset = EasyDict()
    dataset.description = 'Multi-Label-Weather-Recognition'
    dataset.root = os.path.join(save_dir,'imgs')

    # train_image_name = trainval_labels_df.loc[0:split_idx,'path']
    # val_image_name = trainval_labels_df.loc[split_idx:,'path']
    # test_image_name = test_labels_df['path']
    dataset.image_name = trainval_labels_df['path'].to_list()+ test_labels_df['path'].to_list()
    print(len(dataset.image_name))
    dataset.label = np.concatenate((trainval_labels_df.iloc[:,1:].to_numpy().astype(float), test_labels_df.iloc[:,1:].to_numpy().astype(float)), axis=0)
    assert dataset.label.shape == (10000, 5)
    dataset.attr_name = ['Sunny','Cloudy','Foggy','Rainy','Snowy']
    dataset.attributes=attr_words    
    # dataset.attributes=attr_words   
    dataset.neg_attributes=neg_attr_words
    dataset.expand_pos_attr_words=None
    dataset.expand_neg_attr_words=None

    dataset.partition = EasyDict()
    # dataset.partition.train = np.arange(0, split_idx)  # np.array(range(80000))
    # dataset.partition.val = np.arange(split_idx, train_size)  # np.array(range(80000, 90000))
    # dataset.partition.test = np.arange(train_size, 10000)  # np.array(range(90000, 100000))
    # dataset.partition.trainval = np.arange(0, train_size)  # np.array(range(90000))
    dataset.partition.train = train_indices
    dataset.partition.val = val_indices
    dataset.partition.test = np.arange(train_size, 10000)
    dataset.partition.trainval = np.concatenate([train_indices, val_indices])
    intersection = np.intersect1d(dataset.partition.train, dataset.partition.test)

    print(intersection)
    print(f"train set: {len(dataset.partition.train)}, val set: {len(dataset.partition.val)}, test set: {len(dataset.partition.test)}, trainval set: {len(dataset.partition.trainval)}" )

    dataset.weight_train = np.mean(dataset.label[dataset.partition.train], axis=0).astype(np.float32)
    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    with open(os.path.join(save_dir, 'mlw.pkl'), 'wb+') as f:
        pickle.dump(dataset, f)


if __name__ == "__main__":
    save_dir =  os.path.abspath('../MLW')
    generate_data_description(save_dir)
