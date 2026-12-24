import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from tools.function import get_pedestrian_metrics
from tools.utils import AverageMeter, time_str, ReDirectSTD, set_seed
from solver.scheduler_factory import create_scheduler
from clip import clip

set_seed(605)
device = "cuda"

class BoundaryWeightedClassWeightedLoss(nn.Module):
    """Custom loss for bounded [0, 1] regression targets with boundary focus and class weights."""
    def __init__(self, class_weights=None, threshold=0.5, alpha=3.0, sigma=0.15, beta=0.15):
        super().__init__()
        if class_weights is not None:
            if isinstance(class_weights, torch.Tensor):
                weights_tensor = class_weights.clone().detach()
            else:
                weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer('class_weights', weights_tensor)
        else:
            self.class_weights = None
            
        self.threshold = threshold
        self.alpha = alpha
        self.sigma = sigma
        self.beta = beta

    def forward(self, preds, targets):
        base_loss = F.smooth_l1_loss(preds, targets, beta=self.beta, reduction='none')
        boundary_weights = 1.0 + self.alpha * torch.exp(-((targets - self.threshold) ** 2) / (2 * (self.sigma ** 2)))
        weighted_loss = boundary_weights * base_loss
        
        if self.class_weights is not None:
            weighted_loss = weighted_loss * self.class_weights.view(1, -1)
            
        return weighted_loss.mean()

class LinearProbeClassifier(nn.Module):
    """Linear classification head on top of frozen CLIP features."""
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x, clip_model=None):
        return self.fc(x), None, None

def batch_trainer(epoch, model, clip_model, train_loader, criterion, optimizer, prompt_optimizer, args):
    model.train()
    clip_model.eval()
    loss_meter = AverageMeter()
    gt_list = []
    preds_probs = []

    for step, (imgs, gt_label, _) in enumerate(train_loader):
        imgs = imgs.cuda()
        gt_label = gt_label.cuda().float()

        mask = (gt_label != -1).float()
        gt_label_loss = gt_label.clone()
        gt_label_loss[gt_label_loss == -1] = 0

        with torch.no_grad():
            image_features, _, _ = clip_model.encode_image(imgs.type(clip_model.dtype))
            image_features = image_features.float()
            if image_features.ndim == 3:
                image_features = image_features[:, 0, :]

        logits, _, _ = model(image_features)
        train_probs = torch.sigmoid(logits).float()

        if args.dataset == 'transient':
            train_loss = criterion(train_probs, gt_label_loss)
        else:
            loss_tensor = criterion(train_probs, gt_label_loss)
            train_loss = (loss_tensor * mask).sum() / (mask.sum() + 1e-8)

        optimizer.zero_grad()
        if prompt_optimizer is not None:
            prompt_optimizer.zero_grad()

        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        if prompt_optimizer is not None:
            prompt_optimizer.step()

        loss_meter.update(train_loss.item(), imgs.size(0))
        gt_list.append(gt_label.cpu().numpy())
        preds_probs.append(train_probs.detach().cpu().numpy())

    train_loss = loss_meter.avg
    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)

    return train_loss, gt_label, preds_probs

def valid_trainer(model, clip_model, valid_loader, criterion, args):
    model.eval()
    clip_model.eval()
    loss_meter = AverageMeter()
    preds_probs = []
    gt_list = []

    with torch.no_grad():
        for step, (imgs, gt_label, _) in enumerate(valid_loader):
            imgs = imgs.cuda()
            gt_label = gt_label.cuda()
            gt_list.append(gt_label.cpu().numpy())

            gt_label_loss = gt_label.clone()
            gt_label_loss[gt_label_loss == -1] = 0

            # Handle 5D validation tensors [Batch, Num_Crops, C, H, W] safely
            if imgs.dim() == 5:
                imgs = imgs[:, imgs.size(1) // 2, :, :, :]

            if imgs.shape[-2:] != (224, 224):
                imgs = F.interpolate(imgs, size=(224, 224), mode="bicubic", align_corners=False)

            with torch.no_grad():
                image_features, _, _ = clip_model.encode_image(imgs.type(clip_model.dtype))
                image_features = image_features.float()

                if image_features.ndim == 3:
                    image_features = image_features[:, 0, :]

            valid_logits, _, _ = model(image_features)
            valid_probs = torch.sigmoid(valid_logits)

            if args.dataset == 'transient':
                valid_loss = criterion(valid_probs, gt_label_loss)
            else:
                mask = (gt_label != -1).float()
                loss_tensor = criterion(valid_probs, gt_label_loss)
                valid_loss = (loss_tensor * mask).sum() / (mask.sum() + 1e-8)

            preds_probs.append(valid_probs.detach().cpu().numpy())
            loss_meter.update(valid_loss.item(), imgs.size(0))

    valid_loss = loss_meter.avg
    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)

    return valid_loss, gt_label, preds_probs

def main(args):
    start_time = time_str()
    print(f'start_time is {start_time}')
    
    log_dir = os.path.join('logs', args.dataset)
    os.makedirs(log_dir, exist_ok=True)
    log_dir = os.path.join(log_dir, args.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    
    stdout_file = os.path.join(log_dir, f'stdout_{time_str()}.txt')
    if args.redirector:
        print('redirector stdout')
        ReDirectSTD(stdout_file, 'stdout', False)

    print('-' * 60)
    print(f'train set: {args.dataset} {args.train_split}, valid set: {args.valid_split}, test set: {args.test_split}')
    train_tsfm, valid_tsfm = get_transform(args) 
    
    train_set = MultiModalAttrDataset(args=args, split=args.train_split, transform=train_tsfm) 
    train_loader = DataLoader(
        dataset=train_set,
        batch_size=getattr(args, 'batchsize', 64), 
        shuffle=True,
        num_workers=8,  
        pin_memory=True,  
    )
    valid_set = MultiModalAttrDataset(args=args, split=args.valid_split, transform=valid_tsfm, testing=True) 
    valid_loader = DataLoader(
        dataset=valid_set,
        batch_size=1,
        shuffle=False,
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
    print(f'{args.train_split} set: {len(train_loader.dataset)}, '
          f'{args.valid_split} set: {len(valid_loader.dataset)}, '
          f'{args.test_split} set: {len(test_loader.dataset)}, '
          f'attr_num : {train_set.attr_num}')

    # Load and Freeze CLIP Model completely
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=train_set.attr_num)
    clip_model = clip_model.cuda().eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    # Initialize Linear Probe Classifier Head
    model = LinearProbeClassifier(input_dim=768, num_classes=train_set.attr_num).cuda()
    criterion = BoundaryWeightedClassWeightedLoss(threshold=0.5, alpha=3.0, sigma=0.15, beta=0.15)

    other_class = (args.dataset == 'transient')
    thresholds = 0.5

    # Check if test_only mode is enabled
    test_only = getattr(args, 'test_only', False)

    if not test_only:
        mm_params = [{"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay}]
        epoch_num = 50                                                                                                                                                                                                            
        optimizer = optim.AdamW(mm_params, args.lr, weight_decay=args.weight_decay)
        scheduler = create_scheduler(optimizer, num_epochs=epoch_num, lr=args.lr, warmup_t=5)

        max_ma, max_acc, max_f1 = 0, 0, 0
        start = time.time()

        for i in range(1, epoch_num + 1):
            scheduler.step(i)

            train_loss, _, _ = batch_trainer(
                epoch=i, model=model, clip_model=clip_model, train_loader=train_loader,
                criterion=criterion, optimizer=optimizer, prompt_optimizer=None, args=args
            )
            valid_loss, valid_gt, valid_probs = valid_trainer(
                model=model, clip_model=clip_model, valid_loader=valid_loader, criterion=criterion, args=args
            )

            valid_result = get_pedestrian_metrics(valid_gt, valid_probs, thresholds, other_class)
            print(f'Epoch [{i}/{epoch_num}] | train_loss: {train_loss:.4f} | valid_loss: {valid_loss:.4f}\n',
                'ma: {:.4f}, pos_recall: {:.4f}, neg_recall: {:.4f} \n'.format(
                    valid_result.ma, np.mean(valid_result.label_pos_recall), np.mean(valid_result.label_neg_recall)),
                'Acc: {:.4f}, Prec: {:.4f}, Rec: {:.4f}, F1: {:.4f}'.format(
                    valid_result.instance_acc, valid_result.instance_prec, valid_result.instance_recall,
                    valid_result.instance_f1))                     
                         
            if valid_result.instance_f1 >= max_f1 or valid_result.ma >= max_ma:
                if valid_result.ma > max_ma: max_ma = valid_result.ma
                if valid_result.instance_acc > max_acc: max_acc = valid_result.instance_acc
                if valid_result.instance_f1 >= max_f1: max_f1 = valid_result.instance_f1

                print(f'New best model found at epoch {i}, saving model...')
                torch.save({
                    'epoch': i,
                    'optimizer': optimizer.state_dict(),
                    'model_state_dict': model.state_dict(),
                    'result': valid_result
                }, os.path.join(log_dir, "best_model.pth"))

            print('-' * 60)
    else:
        print("Skipping training (--test_only enabled).")

    # Load the trained best checkpoint for evaluation
    checkpoint_path = os.path.join(log_dir, "best_model.pth")
    if os.path.exists(checkpoint_path):
        print(f"Loading best model checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Successfully loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}! Please verify your experiment name.")

    model.eval()
    print("Evaluating test set...")
    _, test_gt, test_preds = valid_trainer(model, clip_model, test_loader, criterion, args)

    test_result = get_pedestrian_metrics(test_gt, test_preds, thresholds, other_class)
    
    print('*' * 70)
    print(f'Dataset: {args.dataset} | Final Test Split Evaluation Results:')
    print(f'ma: {test_result.ma:.4f}, pos_recall: {np.mean(test_result.label_pos_recall):.4f}, neg_recall: {np.mean(test_result.label_neg_recall):.4f}')
    print(f'Acc: {test_result.instance_acc:.4f}, Prec: {test_result.instance_prec:.4f}, Rec: {test_result.instance_recall:.4f}, F1: {test_result.instance_f1:.4f}')
    print('*' * 70)

if __name__ == '__main__':
    parser = argument_parser()
    parser.add_argument('--test_only', action='store_true', help='Skip training and evaluate existing checkpoint')
    args = parser.parse_args()
    main(args)