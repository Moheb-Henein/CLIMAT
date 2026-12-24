import os
import pprint
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader

from batch_engine import batch_trainer, valid_trainer
from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from loss.CE_loss import *
from models.base_block import *
from tools.function import get_pedestrian_metrics
from tools.utils import time_str, ReDirectSTD, set_seed
from solver.scheduler_factory import create_scheduler, make_scheduler
import torch.optim as optim
from clip import clip
from clip.model import *

set_seed(605)
device = "cuda"

def main(args):
    log_dir = os.path.join('logs', args.dataset, f"{args.experiment_name}_trainval")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    stdout_file = os.path.join(log_dir, f'stdout_{time_str()}.txt')
    if args.redirector:
        ReDirectSTD(stdout_file, 'stdout', False)

    pprint.pprint(OrderedDict(args.__dict__))
    print('-' * 60)
    
    start_time = time_str()
    print(f'--- Starting Final TrainVal Training at {start_time} ---')
    
    # 1. Initialize Datasets & Loaders (Using combined trainval and test)
    train_tsfm, valid_tsfm = get_transform(args) 
    
    # Combine train and val partitions into a single training set (~8,000 samples)
    trainval_set = MultiModalAttrDataset(args=args, split='trainval', transform=train_tsfm) 
    trainval_loader = DataLoader(
        dataset=trainval_set,
        batch_size=args.batchsize, 
        shuffle=True,
        num_workers=8, 
        pin_memory=True, 
    )
    
    test_set = MultiModalAttrDataset(args=args, split=args.test_split, transform=valid_tsfm, testing=True) 
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )
    
    print(f'TrainVal size: {len(trainval_loader.dataset)}, Test size: {len(test_loader.dataset)}, attr_num: {trainval_set.attr_num}')

    # 2. Model & Optimizers Setup
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=trainval_set.attr_num)
    model = TransformerClassifier(args=args, clip_model=clip_model, attr_num=trainval_set.attr_num, attributes=trainval_set.attributes)
    if torch.cuda.is_available():
        model = model.cuda()
        
    mm_params = []
    for name, param in model.named_parameters():
        if any(keyword in name for keyword in args.mmformer_update_parameters):
            mm_params += [{"params": [param], "lr": args.lr, "weight_decay": args.weight_decay}]
            param.requires_grad = True
        else:
            param.requires_grad = False

    clip_params = []
    for name, param in clip_model.named_parameters():
        if any(keyword in name for keyword in args.clip_update_parameters):
            clip_params += [{"params": [param], "lr": args.clip_lr, "weight_decay": args.clip_weight_decay}]
            param.requires_grad = True
        else:
            param.requires_grad = False

    pos_weights = trainval_set.pos_weights.to(device)

    if args.dataset == 'transient':
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    else:
        criterion = AsymmetricLoss(gamma_neg=2, gamma_pos=1)

    # Use the best epoch number discovered during your previous validation run (e.g., 11 or 15)
    target_epochs = getattr(args, 'target_epochs', 15)
    print(f'Training on combined TrainVal set for fixed {target_epochs} epochs...')
            
    prompt_optimizer = optim.AdamW(clip_params, args.clip_lr, weight_decay=args.clip_weight_decay)
    prompt_scheduler = make_scheduler(prompt_optimizer, num_epochs=target_epochs, lr=args.clip_lr, warmup_t=5)
    
    optimizer = optim.AdamW(mm_params, args.lr, weight_decay=args.weight_decay)
    scheduler = create_scheduler(optimizer, num_epochs=target_epochs, lr=args.lr, warmup_t=5)

    # 3. Final Training Loop (No validation checking, trains directly on all 8,000 samples)
    for i in range(1, target_epochs + 1):
        scheduler.step(i)
        prompt_scheduler.step(i)
        
        train_loss, _, _ = batch_trainer(
            epoch=i,
            model=model,
            clip_model=clip_model,
            train_loader=trainval_loader,
            criterion=criterion,
            optimizer=optimizer,
            prompt_optimizer=prompt_optimizer,
            args=args
        )
        print(f'Epoch {i}/{target_epochs} | trainval_loss: {train_loss:.4f}')

    # Save final retrained model checkpoint
    final_model_path = os.path.join(log_dir, "final_trainval_model.pth")
    torch.save({
        'epoch': target_epochs,
        'optimizer': optimizer.state_dict(),
        'model_state_dict': model.state_dict(),
        'clip_model': clip_model.state_dict(),
    }, final_model_path)
    print(f'Final retrained model saved to {final_model_path}')

    # 4. Evaluate on Test Set
    model.eval()
    clip_model.eval()
    
    test_loss, test_gt, test_probs = valid_trainer(
        model=model,
        clip_model=clip_model,
        valid_loader=test_loader,
        criterion=criterion,
        args=args
    )
    
    other_class = (args.dataset == 'transient')
    thresholds_fixed = np.full(test_gt.shape[1], 0.5)
    test_result = get_pedestrian_metrics(test_gt, test_probs, thresholds_fixed, other_class)
    
    print('*' * 70)
    print(f'FINAL TEST RESULTS AFTER RETRAINING ON TRAINVAL (Epoch {target_epochs}):')
    print(f'test_loss: {test_loss:.4f}\n'
          f'ma: {test_result.ma:.4f}, pos_recall: {np.mean(test_result.label_pos_recall):.4f}, neg_recall: {np.mean(test_result.label_neg_recall):.4f}\n'
          f'Acc: {test_result.instance_acc:.4f}, Prec: {test_result.instance_prec:.4f}, Rec: {test_result.instance_recall:.4f}, F1: {test_result.instance_f1:.4f}')
    print('*' * 70)

if __name__ == '__main__':
    parser = argument_parser()
    parser.add_argument('--target_epochs', type=int, default=15, help='Number of epochs to train on trainval based on prior best early stopping epoch')
    args = parser.parse_args()
    main(args)