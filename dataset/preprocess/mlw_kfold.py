import os
import random
import pickle
import numpy as np
import pandas as pd
from easydict import EasyDict
from skmultilearn.model_selection import IterativeStratification

# Set random seeds for reproducibility
np.random.seed(0)
random.seed(0)

attr_words = [
    "The weather is sunny",
    "The weather is cloudy",
    "The weather is foggy",
    "The weather is rainy",
    "The weather is snowy"
]

neg_attr_words = [
    "The weather is not sunny",
    "The weather is not cloudy",
    "The weather is not foggy",
    "The weather is not rainy",
    "The weather is not snowy"
]

def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def generate_data_description(save_dir, n_splits=5):
    """
    Creates a multi-label dataset description file using K-Fold Iterative Stratification 
    to support robust Out-of-Fold (OOF) threshold tuning and model evaluation.
    """
    trainval_path = os.path.join(save_dir, 'train.txt')
    test_path = os.path.join(save_dir, 'test.txt')
    
    # Load labels dataframe
    trainval_labels_df = pd.read_csv(trainval_path, sep=r'\s+', header=None)
    test_labels_df = pd.read_csv(test_path, sep=r'\s+', header=None)
    
    columns = ['path', 'Sunny', 'Cloudy', 'Foggy', 'Rainy', 'Snowy']
    trainval_labels_df.columns = columns
    test_labels_df.columns = columns
    
    train_size = trainval_labels_df.shape[0]
    test_size = test_labels_df.shape[0]
    print(f"trainval set size: {train_size}, test set size: {test_size}")
    
    # 1. Setup K-Fold Iterative Stratification for multi-label distribution preservation
    stratifier = IterativeStratification(n_splits=n_splits, order=1)
    
    X = trainval_labels_df[['path']].to_numpy()
    y = trainval_labels_df[['Sunny', 'Cloudy', 'Foggy', 'Rainy', 'Snowy']].to_numpy().astype(float)
    
    # Generate folds dynamically and store their indices
    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(stratifier.split(X, y)):
        folds.append({
            'train': train_idx,
            'val': val_idx
        })
        print(f"-> Fold {fold_idx + 1}: train samples = {len(train_idx)}, val samples = {len(val_idx)}")

    # 2. Build dataset object container
    dataset = EasyDict()
    dataset.description = 'Multi-Label-Weather-Recognition-KFold'
    dataset.root = os.path.join(save_dir, 'imgs')
    
    dataset.image_name = trainval_labels_df['path'].to_list() + test_labels_df['path'].to_list()
    dataset.label = np.concatenate((y, test_labels_df.iloc[:, 1:].to_numpy().astype(float)), axis=0)
    
    assert dataset.label.shape == (train_size + test_size, 5), f"Expected shape {(train_size + test_size, 5)}, got {dataset.label.shape}"
    
    dataset.attr_name = ['Sunny', 'Cloudy', 'Foggy', 'Rainy', 'Snowy']
    dataset.attributes = attr_words     
    dataset.neg_attributes = neg_attr_words
    dataset.expand_pos_attr_words = None
    dataset.expand_neg_attr_words = None

    # 3. Save partition info (K-folds + full trainval & test index ranges)
    dataset.partition = EasyDict()
    dataset.partition.folds = folds
    dataset.partition.trainval = np.arange(0, train_size)
    dataset.partition.test = np.arange(train_size, train_size + test_size)

    # Calculate class weights across the entire trainval set
    dataset.weight_trainval = np.mean(dataset.label[dataset.partition.trainval], axis=0).astype(np.float32)

    # 4. Save to pickle file
    output_filename = 'mlw_kfold.pkl'
    output_path = os.path.join(save_dir, output_filename)
    
    with open(output_path, 'wb+') as f:
        pickle.dump(dataset, f)
        
    print(f"Successfully saved K-Fold dataset description to: {output_path}")

if __name__ == "__main__":
    save_dir = os.path.abspath('../MLW')
    generate_data_description(save_dir, n_splits=5)