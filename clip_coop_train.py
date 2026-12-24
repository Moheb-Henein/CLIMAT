import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from loss.CE_loss import *
from tools.function import get_pedestrian_metrics
from tools.utils import AverageMeter, time_str, ReDirectSTD, set_seed
from solver.scheduler_factory import make_scheduler
from clip import clip

set_seed(605)
device = "cuda"

class PromptLearner(nn.Module):
    """CoOp Prompt Learner with FP32 parameter stability for FP16 CLIP backbones."""
    def __init__(self, clip_model, attributes, n_ctx=3, ctx_init="The weather is"):
        super().__init__()
        self.clip_model = clip_model
        self.n_ctx = n_ctx
        dtype = clip_model.dtype  # e.g., torch.float16
        embed_dim = clip_model.text_projection.shape[1]

        if ctx_init:
            ctx_init = ctx_init.strip()
            print(f"Initializing prompts with text: '{ctx_init}' (n_ctx={n_ctx})")
            init_tokens = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                init_embedding = clip_model.token_embedding(init_tokens).type(dtype)
            ctx_vectors = init_embedding[0, 1 : 1 + n_ctx, :].clone().float()
            ctx_string = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, embed_dim, dtype=torch.float32)
            nn.init.normal_(ctx_vectors, std=0.02)
            ctx_string = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)

        prompts = [f"{ctx_string} {attr}" for attr in attributes]
        tokenized_prompts = clip.tokenize(prompts).to(device)
        
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("tokenized_prompts", tokenized_prompts)
        self.register_buffer("embed_init", embedding)

    def forward(self):
        embed = self.embed_init # [num_classes, 77, embed_dim] (fp16)
        ctx = self.ctx.to(embed.dtype)           
        
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(embed.size(0), -1, -1)

        n_ctx = self.n_ctx
        prefix = embed[:, :1, :]          # [num_classes, 1, embed_dim]
        suffix = embed[:, 1 + n_ctx:, :]    # [num_classes, 77 - 1 - n_ctx, embed_dim]
        
        x = torch.cat([prefix, ctx, suffix], dim=1)
        return x, self.tokenized_prompts

def encode_text_custom(clip_model, text_embeddings, text_tokens):
    """Custom text encoder keeping dtype and EOS alignment intact."""
    x = text_embeddings.type(clip_model.dtype) + clip_model.positional_embedding.type(clip_model.dtype)
    x = x.permute(1, 0, 2)  # NLD -> LND
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD
    x = clip_model.ln_final(x).type(clip_model.dtype)
    
    x = x[torch.arange(x.shape[0], device=x.device), text_tokens.argmax(dim=-1)] @ clip_model.text_projection
    return x

def batch_trainer(epoch, clip_model, prompt_learner, train_loader, criterion, optimizer, prompt_optimizer, args):
    clip_model.eval()
    prompt_learner.train()
    loss_meter = AverageMeter()
    gt_list = []
    preds_probs_list = []

    for step, (imgs, gt_label, _) in enumerate(train_loader):
        if torch.isnan(prompt_learner.ctx).any() or torch.isinf(prompt_learner.ctx).any():
            nn.init.normal_(prompt_learner.ctx, std=0.02)

        imgs = imgs.cuda()
        gt_label = gt_label.cuda().float()

        mask = (gt_label != -1).float()
        if mask.sum() == 0:
            continue

        gt_label_loss = gt_label.clone()
        gt_label_loss[gt_label_loss == -1] = 0

        text_embeddings, text_tokens = prompt_learner()
        text_features = encode_text_custom(clip_model, text_embeddings, text_tokens).float()
        text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)
        
        logit_scale = clip_model.logit_scale.exp().detach().clamp(max=20.0)

        with torch.no_grad():
            if imgs.dim() == 5:
                imgs = imgs[:, imgs.size(1) // 2, :, :, :]
            
            image_features, _, _ = clip_model.encode_image(imgs.type(clip_model.dtype))
            image_features = image_features.float()
            if image_features.ndim == 3:
                image_features = image_features[:, 0, :]
        
        image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-6)

        logits_per_image = logit_scale * (image_features @ text_features.t())
        logits_per_image = torch.clamp(logits_per_image, min=-15.0, max=15.0)
        
        train_probs = torch.sigmoid(logits_per_image).float()

        if args.dataset == 'transient':
            train_loss = criterion(train_probs, gt_label_loss)
        else:
            loss_tensor = criterion(logits_per_image, gt_label_loss)
            train_loss = (loss_tensor * mask).sum() / (mask.sum() + 1e-8)

        if torch.isnan(train_loss) or torch.isinf(train_loss):
            continue

        if prompt_optimizer is not None:
            prompt_optimizer.zero_grad()
        if optimizer is not None:
            optimizer.zero_grad()

        train_loss.backward()

        if prompt_learner.ctx.grad is not None:
            prompt_learner.ctx.grad = torch.nan_to_num(prompt_learner.ctx.grad, nan=0.0, posinf=1.0, neginf=-1.0)

        torch.nn.utils.clip_grad_norm_(prompt_learner.parameters(), 0.5)
        
        if prompt_optimizer is not None:
            prompt_optimizer.step()
        elif optimizer is not None:
            optimizer.step()

        loss_meter.update(train_loss.item(), imgs.size(0))
        gt_list.append(gt_label.cpu().numpy())
        preds_probs_list.append(train_probs.detach().cpu().numpy())

    if len(gt_list) == 0:
        dummy_gt = np.zeros((1, len(train_loader.dataset.attributes)))
        dummy_preds = np.zeros((1, len(train_loader.dataset.attributes))) + 0.5
        return loss_meter.avg, dummy_gt, dummy_preds

    return loss_meter.avg, np.concatenate(gt_list, axis=0), np.concatenate(preds_probs_list, axis=0)

def valid_trainer(clip_model, prompt_learner, valid_loader, criterion, args):
    clip_model.eval()
    prompt_learner.eval()
    loss_meter = AverageMeter()
    preds_probs = []
    gt_list = []

    text_embeddings, text_tokens = prompt_learner()
    text_features = encode_text_custom(clip_model, text_embeddings, text_tokens).float()
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    logit_scale = clip_model.logit_scale.exp().clamp(max=100.0)

    with torch.no_grad():
        for step, (imgs, gt_label, _) in enumerate(valid_loader):
            imgs = imgs.cuda()
            gt_label = gt_label.cuda()
            gt_list.append(gt_label.cpu().numpy())

            gt_label_loss = gt_label.clone()
            gt_label_loss[gt_label_loss == -1] = 0
            
            # Standard single crop extraction if 5D tensor is passed
            if imgs.dim() == 5:
                imgs = imgs[:, imgs.size(1) // 2, :, :, :]

            if imgs.shape[-2:] != (224, 224):
                imgs = F.interpolate(imgs, size=(224, 224), mode="bicubic", align_corners=False)

            image_features, _, _ = clip_model.encode_image(imgs.type(clip_model.dtype))
            image_features = image_features.float()
            if image_features.ndim == 3:
                image_features = image_features[:, 0, :]
            image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-6)

            image_features = torch.nan_to_num(image_features, nan=0.0, posinf=10.0, neginf=-10.0)
            text_features_clean = torch.nan_to_num(text_features, nan=0.0, posinf=10.0, neginf=-10.0)

            logits_per_image = logit_scale * (image_features @ text_features_clean.t())
            valid_probs = torch.sigmoid(logits_per_image)

            if args.dataset == 'transient':
                valid_loss = criterion(valid_probs, gt_label_loss)
            else:
                mask = (gt_label != -1).float()
                loss_tensor = criterion(logits_per_image, gt_label_loss)
                valid_loss = (loss_tensor * mask).sum() / (mask.sum() + 1e-8)

            preds_probs.append(valid_probs.detach().cpu().numpy())
            loss_meter.update(valid_loss.item(), imgs.size(0))

    valid_loss = loss_meter.avg
    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs, axis=0)
    preds_probs = np.nan_to_num(preds_probs, nan=0.5, posinf=1.0, neginf=0.0)

    return valid_loss, gt_label, preds_probs

def main(args):
    start_time = time_str()
    print(f'start_time is {start_time}')
    log_dir = os.path.join('logs', args.dataset, args.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    
    if args.redirector:
        ReDirectSTD(os.path.join(log_dir, f'stdout_{time_str()}.txt'), 'stdout', False)

    print('-' * 60)
    train_tsfm, valid_tsfm = get_transform(args) 
    
    train_set = MultiModalAttrDataset(args=args, split=args.train_split, transform=train_tsfm) 
    train_loader = DataLoader(dataset=train_set, batch_size=getattr(args, 'batchsize', 64), shuffle=True, num_workers=8, pin_memory=True)
    valid_set = MultiModalAttrDataset(args=args, split=args.valid_split, transform=valid_tsfm, testing=True) 
    valid_loader = DataLoader(dataset=valid_set, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
    test_set = MultiModalAttrDataset(args=args, split=args.test_split, transform=valid_tsfm, testing=True) 
    test_loader = DataLoader(dataset=test_set, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=train_set.attr_num)
    clip_model = clip_model.cuda().eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    prompt_learner = PromptLearner(
        clip_model, 
        train_set.attributes, 
        n_ctx=3, 
        ctx_init="The weather is",
    ).cuda()

    prompt_optimizer = optim.AdamW([prompt_learner.ctx], lr=getattr(args, 'lr', 2e-4), weight_decay=1e-4)
    prompt_scheduler = make_scheduler(prompt_optimizer, num_epochs=args.epoch, lr=getattr(args, 'lr', 1e-3), warmup_t=5)


    criterion = BoundaryWeightedClassWeightedLoss(threshold=0.5, alpha=3.0, sigma=0.15, beta=0.15)
    epoch_num = args.epoch
    max_ma, max_acc, max_f1 = 0, 0, 0

    for i in range(1, epoch_num + 1):
        prompt_scheduler.step(i)
        
        train_loss, _, _ = batch_trainer(
            epoch=i,
            clip_model=clip_model,
            prompt_learner=prompt_learner,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=prompt_optimizer,
            prompt_optimizer=None,
            args=args
        )
        valid_loss, valid_gt, valid_probs = valid_trainer(
            clip_model=clip_model,
            prompt_learner=prompt_learner,
            valid_loader=valid_loader,
            criterion=criterion,
            args=args
        )
        
        other_class = (args.dataset == 'transient')
        thresholds = 0.5
        valid_result = get_pedestrian_metrics(valid_gt, valid_probs, thresholds,other_class)

        print(f'Epoch [{i}/{epoch_num}] train_loss: {train_loss:.4f} | valid_loss: {valid_loss:.4f} | ma: {valid_result.ma:.4f}, F1: {valid_result.instance_f1:.4f}')

        if valid_result.instance_f1 >= max_f1 or valid_result.ma >= max_ma:
            max_ma = max(max_ma, valid_result.ma)
            max_acc = max(max_acc, valid_result.instance_acc)
            max_f1 = max(max_f1, valid_result.instance_f1)

            print(f'--> New best model found at epoch {i}, saving checkpoint...')
            torch.save({'epoch': i, 'prompt_state_dict': prompt_learner.state_dict(), 'result': valid_result}, os.path.join(log_dir, "best_model.pth"))

            test_loss, test_gt, test_probs = valid_trainer(clip_model, prompt_learner, test_loader, criterion, args)
            test_result = get_pedestrian_metrics(test_gt, test_probs, thresholds, other_class)
            print(f'Test Evaluation -> ma: {test_result.ma:.4f}, F1: {test_result.instance_f1:.4f}, Acc: {test_result.instance_acc:.4f}')

if __name__ == '__main__':
    parser = argument_parser()
    args = parser.parse_args()
    main(args)