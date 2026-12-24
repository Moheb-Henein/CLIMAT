import time

import numpy as np
import torch
import log_untils
from tools.utils import AverageMeter, to_scalar

scaler = torch.amp.GradScaler('cuda')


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
        if args.use_GL :
            classifier_loss = criterion(train_probs, gt_label)
            clip_loss = criterion(final_similarity, gt_label)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                train_loss =  classifier_loss + args.alpha * clip_loss
            train_loss =  classifier_loss + args.alpha * clip_loss
        else :
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=True):
                train_loss = criterion(train_probs, gt_label).float()
            
        
        scaler.scale(train_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(clip_model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.step(prompt_optimizer)
        scaler.update()
        loss_meter.update(to_scalar(train_loss))

        gt_list.append(gt_label.cpu().numpy())
        preds_probs.append(train_probs.detach().cpu().numpy())

        metric_logger.update(train_loss=train_loss.item())
        if args.use_GL :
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
                
                # For loss computation, use the center crop logits (index 1) or mean logits
                center_logits = valid_logits.view(b, num_crops, -1)[:, 1, :]
                if args.use_div and final_similarity is not None:
                    # If final_similarity also has crops, handle or slice similarly
                    center_sim = final_similarity.view(b, num_crops, -1)[:, 1, :] if final_similarity.dim() == 2 else final_similarity
                    classifier_loss = criterion(center_logits, gt_label)
                    clip_loss = criterion(center_sim, gt_label)
                    valid_loss = classifier_loss + 0.5 * clip_loss
                else:
                    valid_loss = criterion(center_logits, gt_label)
            else:
                # Standard single-image evaluation fallback: [B, C, H, W]
                imgs = imgs.cuda()
                valid_logits, final_similarity, attns = model(imgs, clip_model=clip_model)
                valid_probs = torch.sigmoid(valid_logits)
                
                if args.use_div and final_similarity is not None:
                    classifier_loss = criterion(valid_logits, gt_label)
                    clip_loss = criterion(final_similarity, gt_label)
                    valid_loss = classifier_loss + 0.5 * clip_loss
                else:
                    valid_loss = criterion(valid_logits, gt_label)
            
            # Safely accumulate attention maps if returned
            if attns and len(attns) > 0:
                accumulated_attn1.append(attns[0].detach().cpu())
            if attns and len(attns) > 1:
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