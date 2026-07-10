from __future__ import absolute_import
from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.function import ratio2weight

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-6, disable_torch_grad_focal_loss=True):
        super(AsymmetricLoss, self).__init__()

        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, y, unk_mask=None):
        """"
        Parameters
        ----------
        x: input logits
        y: targets (multi-label binarized vector)
        """

        # Calculating Probabilities
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # Asymmetric Clipping
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Basic CE calculation
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric Focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)  # pt = p if t > 0 else 1-p
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum()
    
class CEL_Sigmoid(nn.Module):
    def __init__(self, sample_weight=None, size_average=True, attr_idx=None,loss_labels=False):
        super(CEL_Sigmoid, self).__init__()

        self.sample_weight = sample_weight
        self.size_average = size_average
        self.attr_idx = attr_idx
        self.loss_labels = loss_labels

    def forward(self, logits, targets,use_weight=True, unk_mask=None):
        batch_size = logits.shape[0]
        
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
         



        targets_mask = torch.where(targets.detach().cpu() >= 0.5, torch.ones(1), torch.zeros(1))

        if self.sample_weight is not None and use_weight:
            if self.attr_idx is not None and targets_mask.shape[1] != self.sample_weight.shape[0]:
                weight = ratio2weight(targets_mask[:, self.attr_idx], self.sample_weight)
                loss = loss[:, self.attr_idx]
            else:
                weight = ratio2weight(targets_mask, self.sample_weight)
            loss = (loss * weight.cuda())

        
        if self.loss_labels:
            loss = (unk_mask.cuda()*loss).sum()/ batch_size if self.size_average else (unk_mask.cuda()*loss).sum()
        else:
            loss = loss.sum() / batch_size if self.size_average else loss.sum()
        return loss

class MSELoss(nn.Module):
    def __init__(self, size_average=True,loss_labels=False):
        super(MSELoss, self).__init__()
        self.size_average = size_average
        self.mse = nn.MSELoss(reduction='none')
        self.loss_labels = loss_labels
    def forward(self, logits, targets, unk_mask=None):
        batch_size = logits.shape[0]
        loss = self.mse(logits, targets)
        if self.loss_labels:
            loss = (unk_mask.cuda()*loss).sum()/ batch_size if self.size_average else (unk_mask.cuda()*loss).sum()
        else:
            loss = loss.sum() / batch_size if self.size_average else loss.sum()
        return loss
    
class HuberLoss(nn.Module):
    def __init__(self, size_average=True,loss_labels=False):
        super(HuberLoss, self).__init__()
        self.size_average = size_average
        self.mse = nn.HuberLoss(reduction='none')
        self.loss_labels = loss_labels
    def forward(self, logits, targets, unk_mask=None):
        batch_size = logits.shape[0]
        loss = self.mse(logits, targets)
        if self.loss_labels:
            loss = (unk_mask.cuda()*loss).sum()/ batch_size if self.size_average else (unk_mask.cuda()*loss).sum()
        else:
            loss = loss.sum() / batch_size if self.size_average else loss.sum()
        return loss