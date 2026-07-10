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

from sklearn.model_selection import train_test_split




attr_words = [
    # 'Weather is sunny and the scene receives an abundance of sunlight',
    # 'Clouds are clearly observed in scene, they are obscuring the sky.',
    # 'The scene is obscured by haze or fog',
    # 'Snow is clearly seen in the scene',
    # 'The scene is receiving rainfall',
    # 'The scene materials are wet, including snow and ice; surroundings are humid, or covered in mud.',
    # 'sunny',
    # 'cloudy',
    # 'foggy',
    # 'snowy',
    # 'rainy',
    # 'moist'
    'The weather is sunny',
    'The weather is cloudy',
    'The weather is foggy',
    'The weather is snowy',
    'The weather is rainy',
    'The weather is moist',
  ]

neg_attr_words = [
    'The weather is overcast, and the scene is shrouded in shadows',
    'The sky is clear, and no clouds are observed',
    'The scene is clear, and visibility is excellent.',
    'No snow is present in the scene',
    'The scene is dry, it is not raining',
    'The scene is dry, lacking snow, ice, humidity, and mud.'
]

def make_dir(path):
    if os.path.exists(path):
        pass
    else:
        os.mkdir(path)
def generate_data_description(save_dir,columns_to_keep=["path","sunny","clouds","fog","snow","rain","moist"],other=False,split_mode='holdout_split'):
    """
    create a dataset description file, which consists of images, labels
    """
    labels_df = pd.read_csv(os.path.join(save_dir,'annotations/augmented_annotations.tsv'),sep=',',header=None)
    for i in range(1,len(labels_df.columns)):
            # print(labels_df .iloc[:,i])
            # labels_df .iloc[:,i] = labels_df .iloc[:,i].str.split(',').str[0]
            labels_df .iloc[:,i] = pd.to_numeric(labels_df .iloc[:,i], errors='raise', downcast='float')
    labels_df.iloc[:, 1:] = (labels_df.iloc[:, 1:] >= 0.5).astype(int)
    labels_df.columns=["path","dirty","daylight","night","sunrisesunset","dawndusk","sunny","clouds","fog","storm","snow","warm","cold","busy","beautiful",
        "flowers","spring","summer","autumn","winter","glowing","colorful","dull","rugged","midday","dark","bright","dry","moist","windy",
        "rain","ice","cluttered","soothing","stressful","exciting","sentimental","mysterious","boring","gloomy","lush"]
    attributes = columns_to_keep[1:]
    if columns_to_keep != None:
            labels_df = labels_df[columns_to_keep]
    if other:
        labels_df['other'] = np.where(labels_df.iloc[:, 1:].sum(axis=1) == 0, 1, 0)
        attributes = attributes.append('other')
        attr_words.append('Weather conditions are unclear')
    

    

    
        
    
    
    dataset = EasyDict()
    dataset.description = 'TransientAttributes'
    dataset.root = os.path.join(save_dir,'aligned_images/imageAlignedLD') 

    # train_image_name = trainval_labels_df.loc[0:split_idx,'path']
    # val_image_name = trainval_labels_df.loc[split_idx:,'path']
    # test_image_name = test_labels_df['path']
    dataset.image_name = labels_df['path'].to_list()
    # print(len(dataset.image_name))
    dataset.label = labels_df.iloc[:,1:].to_numpy().astype(float)
    # generate stationary column from image paths
    dataset.stationary = [img.split('/')[0] for img in dataset.image_name]
    # Generate stationary to index mapping
    stationary_set = sorted(list(set(dataset.stationary)))
    stationary_to_idx = {stationary: idx for idx, stationary in enumerate(stationary_set)}
    # Convert stationary names to indices
    dataset.stationary_idx = np.array([stationary_to_idx[img.split('/')[0]] for img in dataset.image_name]) 

    # assert dataset.label.shape == (10000, 5)
    # print(stationary_to_idx)
    dataset.attr_name = attributes
    dataset.attributes=attr_words    
    # dataset.attributes=attr_words   
    dataset.neg_attributes=neg_attr_words
    dataset.expand_pos_attr_words=None
    dataset.expand_neg_attr_words=None
    print(f'Data shape is {dataset.label.shape}')
    dataset.partition = EasyDict()
    img_names  = []
    train_anno = os.path.join(save_dir,f'training_test_splits/{split_mode}/train_augmented.txt')
    with open(train_anno, 'r') as f:
        for line in f:
            img_names.append(line.strip())
    mask = labels_df['path'].isin(img_names)
    matching_rows = labels_df[mask]
    print(f'Number of training samples: {len(matching_rows)}')
    trainval_indices = matching_rows.index.tolist()
    train_indices, val_indices = train_test_split(trainval_indices, test_size=0.2, random_state=42)

    img_names  = []
    test_anno = os.path.join(save_dir,f'training_test_splits/{split_mode}/test.txt')
    with open(test_anno, 'r') as f:
        for line in f:
            img_names.append(line.strip())
    mask = labels_df['path'].isin(img_names)
    matching_rows = labels_df[mask]
    print(f'Number of testing samples: {len(matching_rows)}')

    dataset.partition.train = np.array(train_indices)
    dataset.partition.val = np.array(val_indices)
    dataset.partition.test = np.array(matching_rows.index.tolist())
    dataset.partition.trainval = np.array(trainval_indices)

    dataset.weight_train = np.mean(dataset.label[dataset.partition.train], axis=0).astype(np.float32)
    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    with open(os.path.join(save_dir, 'transient_random_split_station_idx_augmented.pkl'), 'wb+') as f:
        pickle.dump(dataset, f)


if __name__ == "__main__":
    save_dir =  os.path.abspath('../transient')
    generate_data_description(save_dir,split_mode='random_split',other=True)
