import os
import pprint
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader

from batch_engine import valid_trainer, batch_trainer
from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from loss.CE_loss import *
from models.base_block import *
from tools.function import get_pedestrian_metrics, count_parameters
from tools.utils import time_str, ReDirectSTD, set_seed
from solver.scheduler_factory import create_scheduler, make_scheduler
import torch.optim as optim
from clip import clip
from clip.model import *
import gc

device = "cuda"

def main(args):
    set_seed(args.seed)
    
    log_dir = os.path.join('logs', args.dataset, args.experiment_name)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    stdout_file = os.path.join(log_dir, f'stdout_{time_str()}.txt')
    if args.redirector:
        ReDirectSTD(stdout_file, 'stdout', False)

    pprint.pprint(OrderedDict(args.__dict__))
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

    pos_weights = train_set.pos_weights.to(device)

    if args.loss_type == 'ASL':
        criterion = AsymmetricLoss(gamma_neg=args.loss_params[0], gamma_pos=args.loss_params[1], disable_torch_grad_focal_loss=True)
    elif args.loss_type == 'MSE':
        criterion = MSELoss()
    elif args.loss_type == 'Huber':
        criterion = torch.nn.SmoothL1Loss()
    elif args.loss_type == 'BoundaryWeightedMSE':   
        criterion = BoundaryWeightedMSELoss(threshold=float(args.loss_params[0]), alpha=float(args.loss_params[1]), sigma=float(args.loss_params[2]))
    elif args.loss_type == 'BoundaryWeightedSmoothL1Loss':
        criterion = BoundaryWeightedSmoothL1Loss(threshold=float(args.loss_params[0]), alpha=float(args.loss_params[1]), sigma=float(args.loss_params[2]), beta=float(args.loss_params[3]))
    elif args.loss_type == 'BoundaryWeightedClassWeightedLoss':
        criterion = BoundaryWeightedClassWeightedLoss(threshold=float(args.loss_params[0]), alpha=float(args.loss_params[1]), sigma=float(args.loss_params[2]), beta=float(args.loss_params[3]), class_weights=pos_weights)
    elif args.loss_type == 'BoundaryWeightedBCEClassWeightedLoss':
        criterion = BoundaryWeightedBCEClassWeightedLoss(threshold=float(args.loss_params[0]), alpha=float(args.loss_params[1]), sigma=float(args.loss_params[2]), class_weights=pos_weights)
    else:
        raise ValueError(f"Unsupported loss type: {args.loss_type}")
    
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
    max_ma, max_acc, max_f1 = 0, 0, 0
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
              f'ma: {valid_result.ma:.4f}, F1: {valid_result.instance_f1:.4f}')
                                   
        # Track improvements based on macro-accuracy (ma)
        current_score = valid_result.cf1
        
        if current_score > max_ma + min_delta:
            max_ma = current_score
            max_acc = max(max_acc, valid_result.instance_acc)
            max_f1 = max(max_f1, valid_result.cf1)
            best_epoch = i
            epochs_no_improve = 0  # Reset patience counter
            
            print(f'New best model found at epoch {i} (ma: {current_score:.4f}), saving model...')
            torch.save({
                'epoch': i,
                'optimizer': optimizer.state_dict(),
                'model_state_dict': model.state_dict(),
                'clip_model': clip_model.state_dict(),
                'result': valid_result,
                'thresholds': thresholds
            }, os.path.join(path, "best_model.pth"))
        else:
            epochs_no_improve += 1
            print(f'No improvement for {epochs_no_improve}/{args.early_stop} epoch(s). Best ma: {max_ma:.4f}')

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
        checkpoint = torch.load(best_model_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        clip_model.load_state_dict(checkpoint['clip_model'])
        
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

        # Display the results if 0.5 threshold is used
        thresholds_fixed = np.full(test_gt.shape[1], 0.5)
        test_result_fixed = get_pedestrian_metrics(test_gt, test_probs, thresholds_fixed, other_class)
        print(f'FINAL TEST RESULTS FOR BEST MODEL (Epoch {best_epoch}) with Fixed 0.5 Threshold:')
        print(f'test_loss: {test_loss:.4f}\n'
              f'ma: {test_result_fixed.ma:.4f}, pos_recall: {np.mean(test_result_fixed.label_pos_recall):.4f}, neg_recall: {np.mean(test_result_fixed.label_neg_recall):.4f}\n'
              f'Acc: {test_result_fixed.instance_acc:.4f}, Prec: {test_result_fixed.instance_prec:.4f}, Rec: {test_result_fixed.instance_recall:.4f}, F1: {test_result_fixed.instance_f1:.4f}')


if __name__ == '__main__':
    parser = argument_parser()
    args = parser.parse_args()
    main(args)