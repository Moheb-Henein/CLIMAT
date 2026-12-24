import os
import random
import pickle
import numpy as np
import pandas as pd
from easydict import EasyDict
from sklearn.model_selection import KFold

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
        os.makedirs(path)

def generate_data_description(save_dir, columns_to_keep=["path", "sunny", "clouds", "fog", "snow", "moist", "rain"], n_splits=5):
    """
    Creates a K-Fold cross-validation dataset description file for the Transient Attributes dataset.
    """
    tsv_path = os.path.join(save_dir, 'annotations/annotations.tsv')
    labels_df = pd.read_csv(tsv_path, sep=r'\s+', header=None)
    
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

    dataset = EasyDict()
    dataset.description = 'TransientAttributes-KFold'
    dataset.root = os.path.join(save_dir, 'aligned_images/imageAlignedLD') 

    dataset.image_name = labels_df['path'].to_list()
    dataset.label = labels_df.iloc[:, 1:].to_numpy().astype(float)
    
    # Generate stationary metadata and indices
    dataset.stationary = [img.split('/')[0] for img in dataset.image_name]
    stationary_set = sorted(list(set(dataset.stationary)))
    stationary_to_idx = {stationary: idx for idx, stationary in enumerate(stationary_set)}
    dataset.stationary_idx = np.array([stationary_to_idx[img.split('/')[0]] for img in dataset.image_name]) 

    dataset.attr_name = attributes
    dataset.attributes = attr_words     
    dataset.neg_attributes = neg_attr_words
    dataset.expand_pos_attr_words = None
    dataset.expand_neg_attr_words = None

    # 1. Split into TrainVal (80%) and Test (20%) sets first
    num_samples = len(labels_df)
    indices = list(range(num_samples))
    random.seed(42)
    random.shuffle(indices)
    
    train_size = int(0.8 * num_samples)
    trainval_indices = indices[:train_size]
    test_indices = indices[train_size:]

    # 2. Setup K-Fold Cross-Validation on the TrainVal subset
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    folds = []
    trainval_array = np.array(trainval_indices)
    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(trainval_array)):
        folds.append({
            'train': trainval_array[tr_idx],
            'val': trainval_array[va_idx]
        })
        print(f"-> Fold {fold_idx + 1}: train samples = {len(tr_idx)}, val samples = {len(va_idx)}")

    # 3. Save partition structures
    dataset.partition = EasyDict()
    dataset.partition.folds = folds
    dataset.partition.trainval = trainval_array
    dataset.partition.test = np.array(test_indices)

    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    # Save as transient_reg.pkl so MultiModalAttrDataset loads it seamlessly
    output_path = os.path.join(save_dir, 'transient_kfold.pkl')
    with open(output_path, 'wb+') as f:
        pickle.dump(dataset, f)
        
    print(f"Successfully saved K-Fold transient dataset description to: {output_path}")

if __name__ == "__main__":
    save_dir = os.path.abspath('../transient')
    generate_data_description(save_dir, n_splits=5)