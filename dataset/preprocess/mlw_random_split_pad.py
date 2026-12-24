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
from sklearn.model_selection import train_test_split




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
    train_test_df = pd.concat([trainval_labels_df,test_labels_df],axis=0,ignore_index=True)
    num_samples = len(train_test_df)
    indices = list(range(num_samples))
    random.seed(42)  # For reproducibility
    random.shuffle(indices)
    train_size = int(0.8 * num_samples)
    train_val_indices = indices[:train_size]
    train_indices, val_indices = train_test_split(train_val_indices, test_size=0.2, random_state=42)
   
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
    dataset.partition.train = np.array(train_indices)
    dataset.partition.val = np.array(val_indices)
    dataset.partition.test = np.array(indices[train_size:])
    dataset.partition.trainval = np.array(train_val_indices)
    intersection = np.intersect1d(dataset.partition.train, dataset.partition.test)

    print(intersection)
    print(f"train set: {len(dataset.partition.train)}, val set: {len(dataset.partition.val)}, test set: {len(dataset.partition.test)}, trainval set: {len(dataset.partition.trainval)}" )
    dataset.weight_train = np.mean(dataset.label[dataset.partition.train], axis=0).astype(np.float32)
    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    with open(os.path.join(save_dir, 'mlw_text_random.pkl'), 'wb+') as f:
        pickle.dump(dataset, f)


if __name__ == "__main__":
    save_dir =  os.path.abspath('../MLW')
    generate_data_description(save_dir)
