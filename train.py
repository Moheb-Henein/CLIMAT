import json
import os
import pprint
from collections import OrderedDict

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # avoids fragmentation at batch 128

import numpy as np
import torch
from torch.utils.data import DataLoader

from batch_engine import valid_trainer, batch_trainer
from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from loss.CE_loss import *
from models.base_block import *
from tools.function import get_pedestrian_metrics, count_parameters
from tools.utils import time_str, ReDirectSTD, set_seed, trained_state, load_trained_state, code_version
from solver.scheduler_factory import create_scheduler, make_scheduler
import torch.optim as optim
from clip import clip
from clip.model import *
import gc

device = "cuda"

def build_criterion(args, pos_weights=None):
    params = args.loss_params
    if args.loss_type == 'ASL':
        return AsymmetricLoss(gamma_neg=params[0], gamma_pos=params[1], reduction='mean')
    if args.loss_type == 'MSE':
        return MSELoss()
    if args.loss_type == 'Huber':
        return torch.nn.SmoothL1Loss()
    class_weights = pos_weights if args.class_weights else None
    boundary = dict(threshold=params[0], alpha=params[1], sigma=params[2])
    if args.loss_type == 'BoundaryWeightedMSE':
        return BoundaryWeightedMSELoss(**boundary)
    if args.loss_type == 'BoundaryWeightedSmoothL1Loss':
        return BoundaryWeightedSmoothL1Loss(**boundary, beta=args.smooth_l1_beta)
    if args.loss_type == 'BoundaryWeightedClassWeightedLoss':
        return BoundaryWeightedClassWeightedLoss(**boundary, beta=params[3], class_weights=class_weights,
                                                 smooth_l1_beta=args.smooth_l1_beta)
    if args.loss_type == 'BoundaryWeightedBCEClassWeightedLoss':
        return BoundaryWeightedBCEClassWeightedLoss(**boundary, class_weights=class_weights)
    raise ValueError(f"Unsupported loss type: {args.loss_type}")


def set_trainable(module, names):
    """Freeze everything except parameters whose name contains one of `names`; return the trained ones."""
    for name, param in module.named_parameters():
        param.requires_grad = any(key in name for key in names)
    return [param for param in module.parameters() if param.requires_grad]


def main(args):
    set_seed(args.seed)
    
    log_dir = os.path.join('logs', args.dataset, args.experiment_name)
    if os.path.exists(os.path.join(log_dir, 'best_model.pth')):
        raise FileExistsError(f'{log_dir} already holds a trained model. Choose another --experiment_name.')
    os.makedirs(log_dir, exist_ok=True)
        
    stdout_file = os.path.join(log_dir, f'stdout_{time_str()}.txt')
    if args.redirector:
        ReDirectSTD(stdout_file, 'stdout', False)

    pprint.pprint(OrderedDict(args.__dict__))
    print(f'Code version: {code_version()}')
    print('-' * 60)
    
    start_time = time_str()
    print(f'--- Starting Single-Split Training at {start_time} ---')
    # 1. Initialize Datasets & Loaders for Dedicated Split
    train_tsfm, valid_tsfm = get_transform(args) 
    
    train_set = MultiModalAttrDataset(args=args, split=args.train_split, transform=train_tsfm) 
    train_loader = DataLoader(
        dataset=train_set,
        batch_size=args.batchsize, 
        shuffle=True,
        num_workers=8, 
        pin_memory=True, 
    )
    
    valid_set = MultiModalAttrDataset(args=args, split=args.valid_split, transform=valid_tsfm, testing=True) 
    valid_loader = DataLoader(
        dataset=valid_set,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )
    
    test_set = MultiModalAttrDataset(args=args, split=args.test_split, transform=valid_tsfm, testing=True) 
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )
    
    print(f'Train size: {len(train_loader.dataset)}, '
          f'Val size: {len(valid_loader.dataset)}, '
          f'Test size: {len(test_loader.dataset)}, '
          f'attr_num : {train_set.attr_num}')

    # 2. Model & Optimizers Setup
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=train_set.attr_num)
    model = TransformerClassifier(args=args, clip_model=clip_model, attr_num=train_set.attr_num, attributes=train_set.attributes)
    if torch.cuda.is_available():
        model = model.cuda()
        
    mm_params = set_trainable(model, args.mmformer_update_parameters)
    clip_params = set_trainable(clip_model, args.clip_update_parameters)

    criterion = build_criterion(args, train_set.pos_weights.to(device))
    epoch_num = args.epoch                            
    count_parameters(model, clip_model, args.mmformer_update_parameters, args.clip_update_parameters)
            
    prompt_optimizer = optim.AdamW(clip_params, args.clip_lr, weight_decay=args.clip_weight_decay)
    prompt_scheduler = make_scheduler(prompt_optimizer, num_epochs=epoch_num, lr=args.clip_lr, warmup_t=10)
    
    optimizer = optim.AdamW(mm_params, args.lr, weight_decay=args.weight_decay)
    scheduler = create_scheduler(optimizer, num_epochs=epoch_num, lr=args.lr, warmup_t=10)

    # 3. Training Loop with Early Stopping & Fixed 0.5 Threshold
    trainer(epoch=epoch_num,
            model=model,
            clip_model=clip_model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            prompt_scheduler=prompt_scheduler,
            prompt_optimizer=prompt_optimizer,
            args=args,
            path=log_dir,
            test_loader=test_loader,
            )


def trainer(epoch, model, clip_model, train_loader, valid_loader, criterion, optimizer, scheduler, prompt_scheduler, prompt_optimizer, args, path, test_loader):
    other_class = False
    best_cf1 = 0
    best_epoch = 0
    
    # Early stopping tracking variables
    epochs_no_improve = 0
    min_delta = 1e-4 
    
    for i in range(1, epoch + 1):
        scheduler.step(i)
        prompt_scheduler.step(i)
        
        train_loss, _, _ = batch_trainer(
            epoch=i,
            model=model,
            clip_model=clip_model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            prompt_optimizer=prompt_optimizer,
            args=args
        )
        
        torch.cuda.empty_cache()
        valid_loss, valid_gt, valid_probs = valid_trainer(
            model=model,
            clip_model=clip_model,
            valid_loader=valid_loader,
            criterion=criterion,
            args=args
        )
        
        # Use a fixed 0.5 threshold across all labels to prevent overfitting
        n_labels = valid_gt.shape[1]
        thresholds = np.full(n_labels, 0.5)
        
        if args.dataset == 'transient':
            other_class = True
            
        valid_result = get_pedestrian_metrics(valid_gt, valid_probs, thresholds, other_class)
        print(f'Epoch {i} | train_loss:{train_loss:.4f} | valid_loss:{valid_loss:.4f} | '
              f'CF1: {valid_result.cf1:.4f}, OF1: {valid_result.of1:.4f}')
                                   
        # Checkpoints are chosen by class-averaged F1 (CF1) on the validation split
        current_score = valid_result.cf1
        
        if current_score > best_cf1 + min_delta:
            best_cf1 = current_score
            best_epoch = i
            epochs_no_improve = 0  # Reset patience counter
            
            print(f'New best model found at epoch {i} (validation CF1: {current_score:.4f}), saving model...')
            torch.save({
                'epoch': i,
                'args': vars(args),
                'code_version': code_version(),
                'model_state_dict': model.state_dict(),
                'clip_model': trained_state(clip_model),
                'valid_cf1': float(current_score),
                'thresholds': thresholds.tolist()
            }, os.path.join(path, "best_model.pth"))
        else:
            epochs_no_improve += 1
            print(f'No improvement for {epochs_no_improve}/{args.early_stop} epoch(s). Best validation CF1: {best_cf1:.4f}')

        # Check Early Termination Condition
        if args.early_stop >0:
            if epochs_no_improve >= args.early_stop:
                print(f'\nEarly stopping triggered! Validation performance has not improved for {args.early_stop} consecutive epochs.')
                print(f'Stopping training early at Epoch {i}. Best model was at Epoch {best_epoch}.')
                break

    # --- End of Training: Load Best Model & Evaluate on Test Set ---
    print('=' * 70)
    print(f'Training completed! Best model was saved at Epoch {best_epoch}.')
    print('Loading best model weights to evaluate on the test set...')
    torch.cuda.empty_cache()  # Clear GPU memory before loading the best model
    gc.collect()  # Run garbage collection to free up memory
    best_model_path = os.path.join(path, "best_model.pth")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        load_trained_state(clip_model, checkpoint['clip_model'])
        
        test_loss, test_gt, test_probs = valid_trainer(
            model=model,
            clip_model=clip_model,
            valid_loader=test_loader,
            criterion=criterion,
            args=args
        )
        test_result = get_pedestrian_metrics(test_gt, test_probs, thresholds, other_class)
        
        print('*' * 70)
        print(f'FINAL TEST RESULTS FOR BEST MODEL (Epoch {best_epoch}):')
        print('Thresholds used: Fixed 0.5')
        print(f'test_loss: {test_loss:.4f}\n'
              f'ma: {test_result.ma:.4f}, pos_recall: {np.mean(test_result.label_pos_recall):.4f}, neg_recall: {np.mean(test_result.label_neg_recall):.4f}\n'
              f'Acc: {test_result.instance_acc:.4f}, Prec: {test_result.instance_prec:.4f}, Rec: {test_result.instance_recall:.4f}, F1: {test_result.instance_f1:.4f}')
        print('*' * 70)

        np.savez_compressed(os.path.join(path, 'test_predictions.npz'), target=test_gt, probability=test_probs)
        summary = {'best_epoch': best_epoch, 'epochs_run': i, 'valid_cf1': float(best_cf1),
                   'mAP': test_result.map, 'CF1': test_result.cf1, 'OF1': test_result.of1,
                   'label_f1': np.asarray(test_result.label_f1).tolist(), 'args': vars(args),
                   'code_version': checkpoint['code_version']}
        with open(os.path.join(path, 'results.json'), 'w') as file:
            json.dump(summary, file, indent=2, default=float)


if __name__ == '__main__':
    parser = argument_parser()
    args = parser.parse_args()
    main(args)