import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

from clip import clip
from config import argument_parser
from dataset.AttrDataset import MultiModalAttrDataset, get_transform
from tools.function import get_pedestrian_metrics
from tools.utils import ReDirectSTD, set_seed, time_str

set_seed(605)
device = "cuda"

def main(args):
    start_time = time_str()
    print(f'start_time is {start_time}')
    
    log_dir = os.path.join('logs', args.dataset)
    os.makedirs(log_dir, exist_ok=True)
    log_dir = os.path.join(log_dir, args.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    
    if args.redirector:
        print('redirector stdout')
        ReDirectSTD(os.path.join(log_dir, f'stdout_{time_str()}.txt'), 'stdout', False)

    print('-' * 60)
    print(f'test set: {args.dataset} {args.test_split}')
    _, valid_tsfm = get_transform(args) 

    other_class = (args.dataset == 'transient')

    test_set = MultiModalAttrDataset(args=args, split=args.test_split, transform=valid_tsfm, testing=True) 
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=args.batch_size if hasattr(args, 'batch_size') else 32,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )
    
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device=device, attr_num=test_set.attr_num)
    clip_model = clip_model.cuda().eval()

    preds_probs_list = []
    gt_list = []
    
    use_tta = getattr(args, 'use_tta', False)

    print(f"Dataset: {args.dataset}")
    print(f"Attributes: {test_loader.dataset.attributes}")
    print(f"Label shape : ({len(test_set)}, {test_set.attr_num})")

    # 1. Tokenize and encode text attributes once outside the loop
    text_tokens = clip.tokenize(test_loader.dataset.attributes).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
    scale_factor = 10.0

    with torch.no_grad():
        for step, (imgs, gt_label, _) in enumerate(test_loader):
            imgs = imgs.cuda()
            batch_size = imgs.size(0)
            gt_list.append(gt_label.cpu().numpy())

            # Handle 5D TTA tensors [Batch, Num_Crops, C, H, W]
            if imgs.dim() == 5:
                b, num_crops, c, h, w = imgs.shape
                # Flatten batch and crop dimensions: [B * num_crops, C, H, W]
                imgs_flat = imgs.view(-1, c, h, w)
                
                image_features, _, _ = clip_model.encode_image(imgs_flat.type(clip_model.dtype))
                image_features = image_features.float()
                if image_features.ndim == 3:
                    image_features = image_features[:, 0, :]
                    
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Compute cosine similarities
                logits_per_image = image_features @ text_features.t()  # shape: [B * num_crops, num_attrs]
                
                # Zero-center logits per crop/image
                logits_per_image = logits_per_image - logits_per_image.mean(dim=-1, keepdim=True)
                
                # Compute probabilities and reshape back to [B, num_crops, num_attrs], then average across crops
                probs = torch.sigmoid(scale_factor * logits_per_image)
                avg_probs = probs.view(b, num_crops, -1).mean(dim=1)
                
                preds_probs_list.append(avg_probs.cpu().numpy())

            else:
                # Standard single-crop inference
                if imgs.shape[-2:] != (224, 224):
                    imgs = F.interpolate(imgs, size=(224, 224), mode="bicubic", align_corners=False)

                image_features, _, _ = clip_model.encode_image(imgs.type(clip_model.dtype))
                image_features = image_features.float()
                if image_features.ndim == 3:
                    image_features = image_features[:, 0, :]
                    
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                logits_per_image = image_features @ text_features.t()  # shape: [batch_size, num_attrs]
                logits_per_image = logits_per_image - logits_per_image.mean(dim=-1, keepdim=True)
                
                probs = torch.sigmoid(scale_factor * logits_per_image)
                preds_probs_list.append(probs.cpu().numpy())

    gt_label = np.concatenate(gt_list, axis=0)
    preds_probs = np.concatenate(preds_probs_list, axis=0)

    test_result = get_pedestrian_metrics(gt_label, preds_probs, 0.5, other_class)
    print('*'*70)
    print(f'Evaluation on test set (TTA={use_tta})\n',
        f'ma: {test_result.ma:.4f}, pos_recall: {np.mean(test_result.label_pos_recall):.4f} , neg_recall: {np.mean(test_result.label_neg_recall):.4f} \n',
        f'Acc: {test_result.instance_acc:.4f}, Prec: {test_result.instance_prec:.4f}, Rec: {test_result.instance_recall:.4f}, F1: {test_result.instance_f1:.4f}')      
    print('*'*70)

if __name__ == '__main__':
    parser = argument_parser()
    args = parser.parse_args()
    main(args)