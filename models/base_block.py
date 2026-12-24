import torch.nn as nn
import torch
from clip import clip
from models.vit import *

class TransformerClassifier(nn.Module):
    def __init__(self, args, clip_model, attr_num, attributes, dim=768, pretrain_path='jx_vit_base_p16_224-80ecf9dd.pth'):
        super().__init__()
        self.args = args
        self.attr_num = attr_num
        self.word_embed = nn.Linear(clip_model.visual.output_dim, dim)
        self.visual_embed = nn.Linear(clip_model.visual.output_dim, dim)
        vit = vit_base()
        vit.load_param(pretrain_path)
        self.norm = vit.norm
        self.weight_layer = nn.ModuleList([nn.Linear(dim, 1) for i in range(self.attr_num)])
        self.dim = dim
        self.text = clip.tokenize(attributes).to("cuda")
        self.bn = nn.BatchNorm1d(self.attr_num)
        
        # Fused sequence = text tokens + every image token (class, region, prompt and patch tokens)
        layout = clip_model.visual.transformer.layout
        kept = len(layout.class_pos) + layout.grid ** 2 if args.vis_prompt_output == 'discard' else layout.length
        self.fusion_len = self.attr_num + kept

        if not args.use_mm_former:
            print('Fusion Transformer replaced by one linear layer over the token sequence')
            self.linear_layer = nn.Linear(self.fusion_len, self.attr_num)
        else:
            self.blocks = vit.blocks[-args.mm_layers:]

    def forward(self, imgs, clip_model):
        mm_attenmap = []
        b_s = imgs.shape[0]
        clip_image_features, all_class = clip_model.visual(imgs.type(clip_model.dtype))
        text_features = clip_model.encode_text(self.text).to("cuda").float()
        
        if self.args.use_GL:
            final_similarity, logits_per_image = clip_model.forward_aggregate(all_class, text_features)
        else: 
            final_similarity = None
            
        textual_features = self.word_embed(text_features).expand(b_s, self.attr_num, self.dim)
        
        # x: [batch, attr_num + image tokens, dim]
        x = torch.cat([textual_features, self.visual_embed(clip_image_features.float())], dim=1)
        
        if self.args.use_mm_former:
            for blk in self.blocks:
                x, attn = blk(x)
                mm_attenmap.append(attn)
        else:
            # To apply a linear layer across the sequence token dimension [Batch, Dim, Tokens]:
            x = x.permute(0, 2, 1)  # [batch, dim, tokens]
            
            x = self.linear_layer(x)  # Shape becomes [Batch, dim, attr_num] if matching dimensions
            x = x.permute(0, 2, 1)    # Shape: [Batch, attr_num, dim]
            
        x = self.norm(x)
        logits = torch.cat([self.weight_layer[i](x[:, i, :]) for i in range(self.attr_num)], dim=1)
        bn_logits = self.bn(logits)
        
        return bn_logits, final_similarity, mm_attenmap