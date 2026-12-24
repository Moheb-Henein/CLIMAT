import time

import numpy as np
import torch
import torch.nn.functional as F
import log_untils
from tools.utils import AverageMeter, to_scalar

scaler = torch.amp.GradScaler('cuda')


def compute_losses(logits, similarity, target, criterion, args):
    """Returns (total, classification, alignment) losses in full precision.

    Losses defined on probabilities get sigmoid(logits); losses that apply the sigmoid themselves
    get the logits, so that it is never applied twice. The alignment loss is the same loss on the
    aggregated image-text similarity: those scores start as probabilities in [0, 1] and pass a learnable
    scale and shift, so the boundary loss takes them as they are and ASL applies its own sigmoid.
    """
    takes_logits = getattr(criterion, 'takes_logits', isinstance(criterion, torch.nn.BCEWithLogitsLoss))
    logits = logits.float()
    classification = criterion(logits if takes_logits else torch.sigmoid(logits), target)
    if not args.use_GL or similarity is None:
        return classification, classification, None
    similarity = similarity.float()
    if args.align_loss == 'bce':
        alignment = F.binary_cross_entropy_with_logits(similarity, target)
    else:
        alignment = criterion(similarity, target)
    return classification + args.alpha * alignment, classification, alignment


def batch_trainer(epoch, model, clip_model, train_loader, criterion, optimizer, prompt_optimizer, args):
    model.train()
    loss_meter = AverageMeter()
    batch_num = len(train_loader)
    gt_list = []
    preds_probs = []
    prompt_lr = prompt_optimizer.param_groups[0]['lr']
    lr = optimizer.param_groups[0]['lr']
    metric_logger = log_untils.MetricLogger(delimiter="  ")
    header = 'Epoch: [{}]'.format(epoch)
    for step, (imgs, gt_label, _,) in enumerate(metric_logger.log_every(train_loader, int(batch_num/2), header)):    
        optimizer.zero_grad()
        prompt_optimizer.zero_grad()
        imgs, gt_label = imgs.cuda(), gt_label.cuda().float()
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
            train_logits, final_similarity, _ = model(imgs, clip_model=clip_model)
        train_probs = torch.sigmoid(train_logits).float()
        train_loss, classifier_loss, clip_loss = compute_losses(train_logits, final_similarity, gt_label, criterion, args)

        scaler.scale(train_loss).backward()
        # Gradients must be unscaled before they are clipped, or the limit shrinks with the loss scale.
        scaler.unscale_(optimizer)
        scaler.unscale_(prompt_optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(clip_model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.step(prompt_optimizer)
        scaler.update()
        loss_meter.update(to_scalar(train_loss))

        gt_list.append(gt_label.cpu().numpy())
        preds_probs.append(train_probs.detach().cpu().numpy())

        metric_logger.update(train_loss=train_loss.item())
        if clip_loss is not None:
            metric_logger.update(classifier_loss=classifier_loss.item())
            metric_logger.update(clip_loss=clip_loss.item())        
        metric_logger.update(prompt_lr=prompt_lr)
        metric_logger.update(VTB_lr=lr)


    train_loss = loss_meter.avg

    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return train_loss, gt_label, preds_probs


def valid_trainer(model, clip_model, valid_loader, criterion, args, attn_map=False):
    model.eval()
    loss_meter = AverageMeter()
    preds_probs = []
    gt_list = []
    accumulated_attn1 = []
    accumulated_attn2 = []
    # Calculate the average inference time for the entire validation set
    total_inference_time = 0
    start_time = time.time()
    with torch.no_grad():
        for step, (imgs, gt_label, _) in enumerate(valid_loader):
            gt_list.append(gt_label.cpu().numpy())
            gt_label = gt_label.cuda().float() # Ensure continuous float for loss
            # Check if we are using 3-crop TTA shape: [B, 3, C, H, W]
            if imgs.dim() == 5:
                b, num_crops, c, h, w = imgs.shape
                # Flatten batch and crop dimensions: [B * 3, C, H, W]
                imgs_flat = imgs.view(-1, c, h, w).cuda()
                
                # Forward pass for all crops simultaneously
                valid_logits, final_similarity, attns = model(imgs_flat, clip_model=clip_model)
                valid_probs = torch.sigmoid(valid_logits) # [B * 3, Num_Classes]
                
                # Reshape back and average probabilities across the 3 TTA crops: [B, Num_Classes]
                valid_probs = valid_probs.view(b, num_crops, -1).mean(dim=1)
                
                # The loss is reported for the center crop (index 1)
                center_logits = valid_logits.view(b, num_crops, -1)[:, 1, :]
                center_sim = None if final_similarity is None else final_similarity.view(b, num_crops, -1)[:, 1, :]
                valid_loss = compute_losses(center_logits, center_sim, gt_label, criterion, args)[0]
            else:
                # Standard single-image evaluation fallback: [B, C, H, W]
                imgs = imgs.cuda()
                valid_logits, final_similarity, attns = model(imgs, clip_model=clip_model)
                valid_probs = torch.sigmoid(valid_logits)
                
                valid_loss = compute_losses(valid_logits, final_similarity, gt_label, criterion, args)[0]

            # Keep the fusion attention maps only on request: they are large
            if attn_map and len(attns) > 0:
                accumulated_attn1.append(attns[0].detach().cpu())
            if attn_map and len(attns) > 1:
                accumulated_attn2.append(attns[1].detach().cpu())
                
            preds_probs.append(valid_probs.detach().cpu().numpy())
            loss_meter.update(to_scalar(valid_loss))
        total_inference_time += time.time() - start_time
    torch.cuda.empty_cache() # Clears unused cached memory periodically
    valid_loss = loss_meter.avg
    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)
    print(f"Average inference time per batch: {total_inference_time / len(valid_loader):.4f} seconds")
    
    if attn_map:   
        attn_maps = []
        if accumulated_attn1:
            attn_maps.append(torch.cat(accumulated_attn1, dim=0))
        if accumulated_attn2:
            attn_maps.append(torch.cat(accumulated_attn2, dim=0))
        return valid_loss, gt_label, preds_probs, attn_maps
    return valid_loss, gt_label, preds_probs