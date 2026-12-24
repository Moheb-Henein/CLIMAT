import os
import random
import pickle
import numpy as np
import pandas as pd
from easydict import EasyDict
from sklearn.model_selection import train_test_split

np.random.seed(0)
random.seed(0)

attr_words = [
    'The weather is sunny',
    'The weather is cloudy',
    'The weather is foggy',
    'The weather is snowy',
    'The weather is moist',
    'The weather is rainy',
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
    if not os.path.exists(path):
        os.mkdir(path)

def generate_data_description(save_dir, columns_to_keep=["path", "sunny", "clouds", "fog", "snow", "moist", "rain"], other=False, split_mode='holdout_split'):
    """
    Create a dataset description file by reading official train/test split text files.
    """
    labels_df = pd.read_csv(os.path.join(save_dir, 'annotations/annotations.tsv'), sep=r'\s+', header=None)
    for i in range(1, len(labels_df.columns)):
        labels_df.iloc[:, i] = labels_df.iloc[:, i].str.split(',').str[0]
        labels_df.iloc[:, i] = pd.to_numeric(labels_df.iloc[:, i], errors='raise', downcast='float')
        
    labels_df.columns = [
        "path", "dirty", "daylight", "night", "sunrisesunset", "dawndusk", "sunny", "clouds", "fog", "storm", "snow", "warm", "cold", "busy", "beautiful",
        "flowers", "spring", "summer", "autumn", "winter", "glowing", "colorful", "dull", "rugged", "midday", "dark", "bright", "dry", "moist", "windy",
        "rain", "ice", "cluttered", "soothing", "stressful", "exciting", "sentimental", "mysterious", "boring", "gloomy", "lush"
    ]
    
    attributes = columns_to_keep[1:]
    if columns_to_keep is not None:
        labels_df = labels_df[columns_to_keep]
    
    if other:
        labels_df['other'] = np.where(labels_df.iloc[:, 1:].sum(axis=1) == 0, 1, 0)
        attributes = attributes + ['other']
        attr_words.append('Weather conditions are unclear')

    dataset = EasyDict()
    dataset.description = 'TransientAttributes'
    dataset.root = os.path.join(save_dir, 'aligned_images/imageAlignedLD') 

    dataset.image_name = labels_df['path'].to_list()
    print(f"Total dataset images loaded: {len(dataset.image_name)}")
    
    dataset.label = labels_df.iloc[:, 1:].to_numpy().astype(float)
    
    # Generate stationary column from image paths
    dataset.stationary = [img.split('/')[0] for img in dataset.image_name]
    stationary_set = sorted(list(set(dataset.stationary)))
    stationary_to_idx = {stationary: idx for idx, stationary in enumerate(stationary_set)}
    dataset.stationary_idx = np.array([stationary_to_idx[img.split('/')[0]] for img in dataset.image_name]) 

    dataset.attr_name = attributes
    dataset.attributes = attr_words     
    dataset.neg_attributes = neg_attr_words
    dataset.expand_pos_attr_words = None
    dataset.expand_neg_attr_words = None

    dataset.partition = EasyDict()

    # 1. Load training image paths from training.txt
    train_anno_path = os.path.join(save_dir, f'training_test_splits/{split_mode}/training.txt')
    with open(train_anno_path, 'r') as f:
        train_img_names = [line.strip() for line in f if line.strip()]

    # 2. Load test image paths from test.txt
    test_anno_path = os.path.join(save_dir, f'training_test_splits/{split_mode}/test.txt')
    with open(test_anno_path, 'r') as f:
        test_img_names = [line.strip() for line in f if line.strip()]

    # Get dataframe indices corresponding to the text file paths
    trainval_indices = labels_df[labels_df['path'].isin(train_img_names)].index.tolist()
    test_indices = labels_df[labels_df['path'].isin(test_img_names)].index.tolist()

    # Carve out validation set from the training pool (e.g., 12.5% of trainval = 10% of total dataset for 70/10/20 split)
    val_ratio = 10.0 / 70.0  # Proportion of train subset to allocate to validation
    train_indices, val_indices = train_test_split(trainval_indices, test_size=val_ratio, random_state=42)

    dataset.partition.train = np.array(train_indices)
    dataset.partition.val = np.array(val_indices)
    dataset.partition.test = np.array(test_indices)
    dataset.partition.trainval = np.array(trainval_indices)

    intersection = np.intersect1d(dataset.partition.train, dataset.partition.test)
    print(f'Train and test sets intersection: {intersection}')
    print(f"train set: {len(dataset.partition.train)}, val set: {len(dataset.partition.val)}, test set: {len(dataset.partition.test)}, trainval set: {len(dataset.partition.trainval)}")

    dataset.weight_train = np.mean(dataset.label[dataset.partition.train], axis=0).astype(np.float32)
    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    output_pkl_path = os.path.join(save_dir, 'transient_reg.pkl')
    with open(output_pkl_path, 'wb+') as f:
        pickle.dump(dataset, f)
    print(f"Successfully saved updated dataset description to {output_pkl_path}")


if __name__ == "__main__":
    save_dir = os.path.abspath('../transient')
    generate_data_description(save_dir, split_mode='random_split', other=False)