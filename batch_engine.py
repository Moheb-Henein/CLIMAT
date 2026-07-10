import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
import log_untils
from tools.utils import AverageMeter, to_scalar, time_str
from tools.function import custom_replace
def batch_trainer(epoch, model,clip_model, train_loader, criterion, optimizer,prompt_optimizer,args
                #   ,clip_model_vit
                ):
    model.train()
    # clip_model.train()
    epoch_time = time.time()
    loss_meter = AverageMeter()
    batch_num = len(train_loader)
    gt_list = []
    preds_probs = []
    prompt_lr = prompt_optimizer.param_groups[0]['lr']
    lr = optimizer.param_groups[0]['lr']
    metric_logger = log_untils.MetricLogger(delimiter="  ")
    header = 'Epoch: [{}]'.format(epoch)
    for step, (imgs, gt_label, _,) in enumerate(metric_logger.log_every(train_loader, int(batch_num/2), header)):    
        batch_time = time.time()
        # print(gt_label,mask)
        imgs, gt_label = imgs.cuda(), gt_label.cuda().float()
        # print(gt_label)
        # train_logits,final_similarity = model(imgs,clip_model=clip_model, mask = mask)
        train_logits,final_similarity,_ = model(imgs,clip_model=clip_model
                                            #   , mask = mask
                                            #   ,clip_model_vit=clip_model_vit
                                              )
        train_probs = torch.sigmoid(train_logits).float()
        # unk_mask = custom_replace(mask,1,0,0)
        if args.use_GL :
            classifier_loss = criterion(train_probs, gt_label,unk_mask=None)
            # classifier_loss = criterion(train_logits, gt_label,unk_mask=unk_mask)
            clip_loss = criterion(final_similarity, gt_label,unk_mask=None)
            train_loss =  classifier_loss + 0.5 * clip_loss
        else :
            # train_loss = criterion(train_logits, gt_label,unk_mask=unk_mask)
            train_loss = criterion(train_probs, gt_label,unk_mask=None).float()
            
        optimizer.zero_grad()
        prompt_optimizer.zero_grad()

        train_loss.backward()#反向传播
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(clip_model.parameters(), 10.0)
        optimizer.step()
        prompt_optimizer.step()
        loss_meter.update(to_scalar(train_loss))

        gt_list.append(gt_label.cpu().numpy())
        # print(train_logits)
        # train_probs = torch.sigmoid(train_logits)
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


def valid_trainer(model,clip_model,valid_loader,criterion,args,attn_map=False):
    model.eval()
    loss_meter = AverageMeter()
    preds_probs = []
    gt_list = []
    if attn_map:
        accumulated_attn1 = []
        accumulated_attn2 = []

    with torch.no_grad():
        for step, (imgs, gt_label, _) in enumerate(valid_loader):
            imgs = imgs.cuda()
            gt_label = gt_label.cuda()       
            gt_list.append(gt_label.cpu().numpy())
            gt_label[gt_label == -1] = 0
            model = model.eval()
            clip_model = clip_model.eval()
            valid_logits,final_similarity, attns = model(imgs,clip_model=clip_model)
            if attn_map:
                accumulated_attn1.append(attns[0].detach().cpu())
                accumulated_attn2.append(attns[1].detach().cpu())
                pass
            valid_probs = torch.sigmoid(valid_logits)
            if args.use_div:
                classifier_loss = criterion(valid_probs, gt_label,unk_mask=None)
                clip_loss = criterion(final_similarity, gt_label,unk_mask=None)
                valid_loss = classifier_loss + 0.5 * clip_loss
            else :
                valid_loss = criterion(valid_probs, gt_label,unk_mask=None)
            preds_probs.append(valid_probs.detach().cpu().numpy())
           
            loss_meter.update(to_scalar(valid_loss))

    valid_loss = loss_meter.avg

    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)
    if attn_map:
        final_attn1 = torch.cat(accumulated_attn1, dim=0)
        final_attn2 = torch.cat(accumulated_attn2, dim=0)
        return valid_loss, gt_label, preds_probs, (final_attn1, final_attn2)
    else:
        return valid_loss, gt_label, preds_probs