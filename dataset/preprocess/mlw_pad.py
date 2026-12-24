import os
import numpy as np
import random
import pickle

from easydict import EasyDict

np.random.seed(0)
random.seed(0)


import os
import numpy as np
from torchvision import transforms#, utils
import pickle
import random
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
    print(f"trainval set: {train_size}, test set: {test_labels_df.shape[0]}")
    val_size = 0.125
    stratifier = IterativeStratification(n_splits=2, order=1, sample_distribution_per_fold=[val_size, 1.0 - val_size])
    
    # The stratifier produces indices for the splits
    train_indices, val_indices = next(stratifier.split(trainval_labels_df[['path']], trainval_labels_df[['Sunny','Cloudy','Foggy','Rainy','Snowy']]))
    dataset = EasyDict()
    dataset.description = 'Multi-Label-Weather-Recognition'
    dataset.root = os.path.join(save_dir,'imgs')

    dataset.image_name = trainval_labels_df['path'].to_list()+ test_labels_df['path'].to_list()
    print(len(dataset.image_name))
    dataset.label = np.concatenate((trainval_labels_df.iloc[:,1:].to_numpy().astype(float), test_labels_df.iloc[:,1:].to_numpy().astype(float)), axis=0)
    assert dataset.label.shape == (10000, 5)
    dataset.attr_name = ['Sunny','Cloudy','Foggy','Rainy','Snowy']
    dataset.attributes=attr_words    
    dataset.neg_attributes=neg_attr_words
    dataset.expand_pos_attr_words=None
    dataset.expand_neg_attr_words=None

    dataset.partition = EasyDict()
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
