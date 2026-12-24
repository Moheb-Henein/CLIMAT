from __future__ import absolute_import
from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.function import ratio2weight

class ClassWiseAsymmetricLoss(nn.Module):
    def __init__(self, num_classes=5, gamma_pos=None, gamma_neg=None, margin=None):
        super().__init__()
        # Set default vectors if none provided
        self.gamma_pos = gamma_pos if gamma_pos is not None else torch.zeros(num_classes)
        self.gamma_neg = gamma_neg if gamma_neg is not None else torch.ones(num_classes) * 5.0
        self.margin = margin if margin is not None else torch.ones(num_classes) * 0.05
        
    def forward(self, x, y):
        # x: model logits, y: targets (0 or 1)
        xs_p = torch.sigmoid(x)
        xs_n = 1.0 - xs_p
        
        # Move hyperparameter vectors to the correct device
        self.gamma_pos = self.gamma_pos.to(x.device)
        self.gamma_neg = self.gamma_neg.to(x.device)
        self.margin = self.margin.to(x.device)

        # Asymmetric Probability Shifting (Class-wise margin)
        if self.margin.max() > 0:
            # Expand margin to match batch size
            m_expanded = self.margin.unsqueeze(0) 
            xs_n = (xs_n + m_expanded).clamp(max=1.0)

        # Positive and Negative losses
        loss_pos = y * torch.log(xs_p.clamp(min=1e-8))
        loss_neg = (1 - y) * torch.log(xs_n.clamp(min=1e-8))
        
        # Asymmetric Focusing (Class-wise gammas)
        # Expand gammas to match batch size [B, num_classes]
        gp_expanded = self.gamma_pos.unsqueeze(0)
        gn_expanded = self.gamma_neg.unsqueeze(0)
        
        loss_pos *= (1 - xs_p) ** gp_expanded
        loss_neg *= (1 - xs_n) ** gn_expanded
        
        loss = -loss_pos - loss_neg
        return loss.mean()
    
class AsymmetricLoss(nn.Module):
    takes_logits = True

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-6, disable_torch_grad_focal_loss=True, reduction="sum"):
        super(AsymmetricLoss, self).__init__()
        self.reduction = reduction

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
            # Never switch gradients on here: that would also happen inside a caller's no_grad block.
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.disable_torch_grad_focal_loss):
                pt0 = xs_pos * y
                pt1 = xs_neg * (1 - y)  # pt = p if t > 0 else 1-p
                pt = pt0 + pt1
                one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
                one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss *= one_sided_w

        return -loss.mean() if self.reduction == "mean" else -loss.sum()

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


class BoundaryWeightedMSELoss(nn.Module):
    def __init__(self, threshold=0.5, alpha=3.0, sigma=0.15):
        """
        Args:
            threshold (float): The decision boundary (default 0.5).
            alpha (float): Maximum multiplier for samples at the boundary.
            sigma (float): Controls the width of the boundary penalty zone.
        """
        super().__init__()
        self.threshold = threshold
        self.alpha = alpha
        self.sigma = sigma

    def forward(self, preds, targets):
        # 1. Standard element-wise squared error
        base_loss = (preds - targets) ** 2
        
        # 2. Compute higher weights for targets close to the 0.5 boundary
        # Using a Gaussian curve centered at the threshold
        boundary_weights = 1.0 + self.alpha * torch.exp(-((targets - self.threshold) ** 2) / (2 * (self.sigma ** 2)))
        
        # 3. Apply weights and return mean
        weighted_loss = boundary_weights * base_loss
        return weighted_loss.mean()


class BoundaryWeightedSmoothL1Loss(nn.Module):
    def __init__(self, threshold=0.5, alpha=3.0, sigma=0.15, beta=1.0):
        """
        Args:
            threshold (float): Decision boundary (default 0.5).
            alpha (float): Maximum boundary weight boost (default 3.0 -> up to 4x).
            sigma (float): Width of the boundary penalty zone (default 0.15).
            beta (float): Threshold where Smooth L1 transitions from quadratic to linear.
        """
        super().__init__()
        self.threshold = threshold
        self.alpha = alpha
        self.sigma = sigma
        self.beta = beta

    def forward(self, preds, targets):
        # 1. Compute element-wise Smooth L1 loss (reduction='none' keeps shape [B, C])
        base_loss = F.smooth_l1_loss(preds, targets, beta=self.beta, reduction='none')
        
        # 2. Compute higher weights for targets close to the 0.5 boundary
        boundary_weights = 1.0 + self.alpha * torch.exp(-((targets - self.threshold) ** 2) / (2 * (self.sigma ** 2)))
        
        # 3. Apply weights and return mean
        weighted_loss = boundary_weights * base_loss
        return weighted_loss.mean()

class BoundaryWeightedClassWeightedLoss(nn.Module):
    """Smooth L1 on probabilities, weighted by two peaks at threshold - beta and threshold + beta."""
    def __init__(self, class_weights=None, threshold=0.5, alpha=3.0, sigma=0.15, beta=0.15, smooth_l1_beta=1.0):
        super().__init__()
        self.smooth_l1_beta = smooth_l1_beta
        if class_weights is not None:
            if isinstance(class_weights, torch.Tensor):
                weights_tensor = class_weights.clone().detach()
            else:
                weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer('class_weights', weights_tensor)
        else:
            self.class_weights = None
            
        self.alpha = alpha
        self.sigma = sigma
        self.beta = beta
        self.threshold = threshold

    def forward(self, preds, targets):
        base_loss = F.smooth_l1_loss(preds, targets, beta=self.smooth_l1_beta, reduction='none')

        weight_left = torch.exp(-((targets - (self.threshold - self.beta)) ** 2) / (2 * (self.sigma ** 2)))
        weight_right = torch.exp(-((targets - (self.threshold + self.beta)) ** 2) / (2 * (self.sigma ** 2)))
        
        boundary_weights = 1.0 + self.alpha * (weight_left + weight_right)
        weighted_loss = boundary_weights * base_loss
        
        if self.class_weights is not None:
            weighted_loss = weighted_loss * self.class_weights.view(1, -1)
            
        return weighted_loss.mean()

class BoundaryWeightedBCEClassWeightedLoss(nn.Module):
    takes_logits = True

    def __init__(self, class_weights=None, threshold=0.5, alpha=3.0, sigma=0.15):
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

    def forward(self, preds, targets):
        """
        preds: Raw model outputs (logits) of shape [Batch_size, Attr_num]
        targets: Binary ground truth (0 or 1) of shape [Batch_size, Attr_num]
        """
        # 1. Base Binary Cross-Entropy Loss per element (no reduction)
        # Using BCEWithLogitsLoss is numerically stable compared to sigmoid + BCE separately.
        base_loss = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
        
        # 2. Map logits to probabilities to evaluate against the decision threshold
        
        # 3. Boundary weights: Dynamically penalize predictions hovering near the 0.5 threshold
        boundary_weights = 1.0 + self.alpha * torch.exp(-((targets - self.threshold) ** 2) / (2 * (self.sigma ** 2)))
        
        # 4. Combine base BCE error with boundary focus
        weighted_loss = boundary_weights * base_loss
        
        # 5. Apply class weights to handle extreme imbalance across rare weather classes
        if self.class_weights is not None:
            weighted_loss = weighted_loss * self.class_weights.view(1, -1)
            
        return weighted_loss.mean()