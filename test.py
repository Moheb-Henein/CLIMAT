import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from batch_engine import valid_trainer
from models.base_block import *
from tools.function import get_pedestrian_metrics
from tools.utils import set_seed, load_trained_state
from clip import clip
from clip.model import *
from train import build_criterion, set_trainable

set_seed(605)
device = "cuda"

def main(args):
    print("=" * 70)
    print(f"Running standalone evaluation on test set for dataset: {args.dataset}")
    print("=" * 70)

    # 1. Setup Data Transform and Test Dataset/Loader
    _, valid_tsfm = get_transform(args) 
    
    # If using k-fold, specify which fold you want to test (e.g., fold_idx=0)
    fold_idx = getattr(args, 'fold_idx', 0)
    print(f"Evaluating using test split for Fold {fold_idx}")

    test_set = MultiModalAttrDataset(
        args=args, 
        split=args.test_split, 
        transform=valid_tsfm, 
        testing=True, 
        fold_idx=fold_idx
    ) 
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )
    
    print(f"Test set size: {len(test_loader.dataset)}, attr_num: {test_set.attr_num}")

    # 2. Initialize Model Architecture
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=test_set.attr_num)
    model = TransformerClassifier(
        args=args, 
        clip_model=clip_model, 
        attr_num=test_set.attr_num, 
        attributes=test_set.attributes
    )
    if torch.cuda.is_available():
        model = model.cuda()

    set_trainable(model, args.mmformer_update_parameters)
    set_trainable(clip_model, args.clip_update_parameters)

    # 3. Locate and Load the Best Model Checkpoint
    log_dir = os.path.join('logs', args.dataset, args.experiment_name)
    checkpoint_path = os.path.join(log_dir, "best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find checkpoint at: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    load_trained_state(clip_model, checkpoint['clip_model'])
    
    saved_epoch = checkpoint.get('epoch', 'Unknown')
    saved_thresholds = checkpoint.get('thresholds', None)
    
    print(f"Successfully loaded model from Epoch {saved_epoch}")
    if saved_thresholds is not None:
        print(f"Loaded optimal thresholds: {saved_thresholds}")
    else:
        print("Warning: No thresholds found in checkpoint, defaulting to 0.5")
        saved_thresholds = 0.5

    # 4. Run Evaluation on Test Set
    model.eval()
    clip_model.eval()
    
    criterion = build_criterion(args)

    test_loss, test_gt, test_probs = valid_trainer(
        model=model,
        clip_model=clip_model,
        valid_loader=test_loader,
        criterion=criterion,
        args=args
    )

    other_class = (args.dataset == 'transient')
    test_result = get_pedestrian_metrics(test_gt, test_probs, saved_thresholds, other_class)

    # 5. Print Results
    print('*' * 70)
    print(f'FINAL TEST RESULTS (Fold {fold_idx}, Checkpoint Epoch {saved_epoch}):')
    print(f'test_loss: {test_loss:.4f}\n'
          f'ma: {test_result.ma:.4f}, pos_recall: {np.mean(test_result.label_pos_recall):.4f}, neg_recall: {np.mean(test_result.label_neg_recall):.4f}\n'
          f'Acc: {test_result.instance_acc:.4f}, Prec: {test_result.instance_prec:.4f}, Rec: {test_result.instance_recall:.4f}, F1: {test_result.instance_f1:.4f}')
    print('*' * 70)

if __name__ == '__main__':
    parser = argument_parser()
    # Optionally add a fold argument if you want to switch folds via command line
    parser.add_argument('--fold_idx', type=int, default=0, help='Which fold checkpoint to evaluate')
    args = parser.parse_args()
    main(args)