from collections import OrderedDict
from typing import Tuple, Union
import math
from functools import reduce
from operator import mul
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()

        # all conv layers have stride 1. an avgpool is performed after the second convolution when stride > 1
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        self.stride = stride

        if stride > 1 or inplanes != planes * Bottleneck.expansion:
            # downsampling layer is prepended with an avgpool, and the subsequent convolution has stride 1
            self.downsample = nn.Sequential(OrderedDict([
                ("-1", nn.AvgPool2d(stride)),
                ("0", nn.Conv2d(inplanes, planes * self.expansion, 1, stride=1, bias=False)),
                ("1", nn.BatchNorm2d(planes * self.expansion))
            ]))

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu3(out)
        return out


class AttentionPool2d(nn.Module):
    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.randn(spacial_dim ** 2 + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3]).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (HW+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (HW+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x, key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )

        return x[0]


class ModifiedResNet(nn.Module): #ResNet
    """
    A ResNet class that is similar to torchvision's but contains the following changes:
    - There are now 3 "stem" convolutions as opposed to 1, with an average pool instead of a max pool.
    - Performs anti-aliasing strided convolutions, where an avgpool is prepended to convolutions with stride > 1
    - The final pooling layer is a QKV attention instead of an average pool
    """

    def __init__(self, args, layers, output_dim, heads, input_resolution=224, width=64):
        super().__init__()
        self.args = args
        self.output_dim = output_dim
        self.input_resolution = input_resolution

        # the 3-layer stem
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        # residual layers
        self._inplanes = width  # this is a *mutable* variable used during construction
        self.layer1 = self._make_layer(width, layers[0])
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        embed_dim = width * 32  # the ResNet feature dimension
        self.attnpool = AttentionPool2d(input_resolution // 32, embed_dim, heads, output_dim)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]

        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        def stem(x):
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.relu2(self.bn2(self.conv2(x)))
            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.avgpool(x)
            return x
        
        x = x.type(self.conv1.weight.dtype)#torch.Size([1, 3, 224, 224])
        x = stem(x)#torch.Size([1, 64, 56, 56])
        x = self.layer1(x)#torch.Size([1, 256, 56, 56])
        x = self.layer2(x)#torch.Size([1, 512, 28, 28])
        x = self.layer3(x)#torch.Size([1, 1024, 14, 14])
        x = self.layer4(x)#torch.Size([1, 2048, 7, 7])
        x = self.attnpool(x)#torch.Size([1, 1024])
        
        return x


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELUFunction(torch.autograd.Function):
    """x * sigmoid(1.702 x), keeping only x for the backward pass to save memory."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(1.702 * x)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        s = torch.sigmoid(1.702 * x)
        return grad * (s + 1.702 * x * s * (1 - s))


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return QuickGELUFunction.apply(x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None):
        y = self.ln_1(x)
        if attn_mask is not None:
            attn_mask = attn_mask.to(dtype=y.dtype, device=y.device)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=attn_mask)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


def prompt_init_bound(width):
    """Uniform bound used by Visual Prompt Tuning for prompt initialisation."""
    return math.sqrt(6. / float(3 * reduce(mul, (14, 14), 1) + width))


class RegionLayout:
    """Token positions of the visual sequence, and the region attention mask built from them.

    Order: [CLS_G, P_G, CLS_R1, P_R1, ..., CLS_Rn, P_Rn, patches]. Every region gets
    floor(prompt_num / (div_num + 1)) prompts and the global set gets the rest, so the total is
    always prompt_num. Without regions, all prompts belong to the global set.
    """

    def __init__(self, grid: int, prompt_num: int, div_num: int = 0, overlap_row: int = 0):
        per_region = prompt_num // (div_num + 1)
        self.grid = grid
        self.prompt_counts = [prompt_num - div_num * per_region] + [per_region] * div_num
        self.class_pos, self.prompt_pos = [], []
        pos = 0
        for count in self.prompt_counts:
            self.class_pos.append(pos)
            self.prompt_pos.append(list(range(pos + 1, pos + 1 + count)))
            pos += 1 + count
        self.patch_start = pos
        self.length = pos + grid ** 2

        # Horizontal bands with row counts as equal as possible, optionally widened at inner edges.
        edges = [round(i * grid / div_num) for i in range(div_num + 1)] if div_num else []
        half = overlap_row // 2
        self.bands = [(max(edges[i] - half, 0), min(edges[i + 1] + half, grid)) for i in range(div_num)]

    def region_tokens(self, region):
        """Positions of the class token and prompts of region 0..div_num-1."""
        return [self.class_pos[region + 1]] + self.prompt_pos[region + 1]

    def band_patches(self, region):
        first, last = self.bands[region]
        return list(range(self.patch_start + first * self.grid, self.patch_start + last * self.grid))

    def attention_mask(self):
        """Additive mask: a region's tokens see only themselves and their own band of patches."""
        mask = torch.zeros(self.length, self.length)
        for region in range(len(self.bands)):
            rows = self.region_tokens(region)
            blocked = torch.ones(self.length, dtype=torch.bool)
            blocked[rows + self.band_patches(region)] = False
            for row in rows:
                mask[row, blocked] = float("-inf")
        return mask


class VisualTransformer(nn.Module):
    """CLIP image encoder blocks with visual prompts inserted before the first layer (VPT-shallow)."""

    def __init__(self, args, width: int, layers: int, heads: int, grid: int):
        super().__init__()
        self.args = args
        self.width = width
        self.layers = layers
        self.prompt_num = args.vis_prompt
        self.layout = RegionLayout(grid, self.prompt_num, args.div_num if args.use_div else 0, args.overlap_row)
        bound = prompt_init_bound(width)
        self.prompt_deep = nn.Parameter(torch.empty(1, self.prompt_num, 1, width).uniform_(-bound, bound))
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads) for _ in range(layers)])
        mask = self.layout.attention_mask() if args.use_div and args.use_vismask else None
        self.register_buffer("region_mask", mask, persistent=False)

    def insert_prompts(self, x):
        """[classes, patches] -> [CLS_G, P_G, CLS_R1, P_R1, ..., patches]"""
        prompts = self.prompt_deep[0].to(x.dtype).expand(-1, x.shape[1], -1)
        parts, used = [], 0
        for idx, count in enumerate(self.layout.prompt_counts):
            parts += [x[idx:idx + 1], prompts[used:used + count]]
            used += count
        return torch.cat(parts + [x[len(self.layout.prompt_counts):]], dim=0)

    def forward(self, x: torch.Tensor):
        layout, mask = self.layout, self.region_mask
        class_pos = layout.class_pos
        x = self.insert_prompts(x)
        assert x.shape[0] == layout.length, f"expected {layout.length} visual tokens, got {x.shape[0]}"

        for layer, block in enumerate(self.resblocks):
            x = block(x, mask)
            if layer == 0 and self.args.vis_prompt_output == "discard":
                keep = layout.class_pos + list(range(layout.patch_start, layout.length))
                x = x[keep]
                mask = mask[keep][:, keep] if mask is not None else None
                class_pos = list(range(len(layout.class_pos)))
        return x, x[class_pos].permute(1, 0, 2)


class TextTransformer(nn.Module):
    """CLIP text encoder blocks with separate learnable prompts per label in every layer (deep prompts).

    The prompts sit after the text tokens. Their outputs are discarded and replaced at each layer.
    CLIP's text attention is causal and the text feature is read at the end-of-text token, so that
    token has to be allowed to attend to the prompts; otherwise they cannot affect the feature.
    """

    def __init__(self, args, width: int, layers: int, heads: int, context_length: int, attr_num: int):
        super().__init__()
        self.args = args
        self.width = width
        self.layers = layers
        self.heads = heads
        self.context_length = context_length
        self.prompt_num = args.text_prompt if args.use_textprompt else 0
        bound = prompt_init_bound(width)
        self.prompt_text_deep = nn.Parameter(
            torch.empty(layers, self.prompt_num, attr_num, width).uniform_(-bound, bound))
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def attention_mask(self, eot=None, device=None):
        length = self.context_length + self.prompt_num
        mask = torch.full((length, length), float("-inf"), device=device).triu_(1)
        if self.prompt_num == 0 or eot is None or not self.args.text_prompt_visible:
            return mask
        mask = mask.repeat(len(eot), 1, 1)
        mask[torch.arange(len(eot), device=device), eot, self.context_length:] = 0
        return mask.repeat_interleave(self.heads, dim=0)

    def forward(self, x: torch.Tensor, eot: torch.Tensor = None):
        mask = self.attention_mask(eot, x.device)
        for layer, block in enumerate(self.resblocks):
            if self.prompt_num:
                x = torch.cat([x[:self.context_length], self.prompt_text_deep[layer].to(x.dtype)], dim=0)
            x = block(x, mask)
        return x


class VisionTransformer(nn.Module):
    def __init__(self, args, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        super().__init__()
        self.args = args
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        grid = input_resolution // patch_size
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(grid ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        if args.use_div:
            self.part_class_embedding = nn.Parameter(torch.zeros(args.div_num, width))
        self.transformer = VisualTransformer(args, width, layers, heads, grid)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def init_region_classes(self):
        """Start every region class token from CLIP's own class token (with its position embedding)."""
        if self.args.use_div:
            with torch.no_grad():
                self.part_class_embedding.copy_(self.class_embedding + self.positional_embedding[0])

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # [batch, width, grid, grid]
        x = x.flatten(2).permute(0, 2, 1)  # [batch, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        if self.args.use_div:
            regions = self.part_class_embedding.to(x.dtype).expand(x.shape[0], -1, -1)
            x = torch.cat([x[:, :1], regions, x[:, 1:]], dim=1)
        x = self.ln_pre(x)
        x, all_class = self.transformer(x.permute(1, 0, 2))
        x = x.permute(1, 0, 2)
        return x @ self.proj, all_class @ self.proj


class SoftmaxWithTemperature(nn.Module):
    def __init__(self, initial_temperature=1.0):
        super(SoftmaxWithTemperature, self).__init__()
        self.temperature = nn.Parameter(torch.tensor(initial_temperature))

    def forward(self, logits):
        scaled_logits = logits / self.temperature
        softmax_output = torch.softmax(scaled_logits, dim=-1)
        return softmax_output


class CLIP(nn.Module):
    def __init__(self,
                 args,
                 embed_dim: int,
                 # vision
                 image_resolution: int,
                 vision_layers: Union[Tuple[int, int, int, int], int],
                 vision_width: int,
                 vision_patch_size: int,
                 # text
                 context_length: int,
                 vocab_size: int,
                 transformer_width: int,
                 transformer_heads: int,
                 transformer_layers: int,
                 attr_num:int
                 ):

        super().__init__()
        self.args = args
        self.context_length = context_length
        if args.use_GL :
            self.softmax_model = SoftmaxWithTemperature()
            self.agg_bn = nn.BatchNorm1d(attr_num)
        
        if isinstance(vision_layers, (tuple, list)):
            vision_heads = vision_width * 32 // 64
            self.visual = ModifiedResNet(
                args=args,
                layers=vision_layers,
                output_dim=embed_dim,
                heads=vision_heads,
                input_resolution=image_resolution,
                width=vision_width,
            )
        else:
            vision_heads = vision_width // 64
            self.visual = VisionTransformer(
                args=args,
                input_resolution=image_resolution,
                patch_size=vision_patch_size,
                width=vision_width,
                layers=vision_layers,
                heads=vision_heads,
                output_dim=embed_dim
            )
        
        self.transformer = TextTransformer(args, transformer_width, transformer_layers, transformer_heads,
                                           context_length, attr_num)

        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)

        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))#torch.empty()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)

        if isinstance(self.visual, ModifiedResNet):
            if self.visual.attnpool is not None:
                std = self.visual.attnpool.c_proj.in_features ** -0.5
                nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.k_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.v_proj.weight, std=std)
                nn.init.normal_(self.visual.attnpool.c_proj.weight, std=std)

            for resnet_block in [self.visual.layer1, self.visual.layer2, self.visual.layer3, self.visual.layer4]:
                for name, param in resnet_block.named_parameters():
                    if name.endswith("bn3.weight"):
                        nn.init.zeros_(param)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def encode_image(self, image):
        return self.visual(image.type(self.dtype))

    def encode_text(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model] [text_len,77,512]
        x = x + self.positional_embedding.type(self.dtype)
        
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, eot=text.argmax(dim=-1))
        
        x = x.permute(1, 0, 2)  # LND -> NLD#torch.Size([5, 77, 512])
        x = self.ln_final(x).type(self.dtype)#torch.Size([5, 77, 512])
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection#torch.Size([5, 512])
        return x
    
    def forward_aggregate(self, image, text):
        all_class = (image / image.norm(dim=-1, keepdim=True)).float()
        text_features = (text / text.norm(dim=-1, keepdim=True)).float()
        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * all_class @ text_features.t()
        
        similarity = self.softmax_model(logits_per_image)
        global_similarity = similarity[:,0]
        if similarity.shape[1] == 1:  # no regions: only the global class token is aligned
            return self.agg_bn(global_similarity), logits_per_image
        local_similarity = similarity[:,1:]                
        # Vectorized max and min across the local tokens dimension (dim=1)
        max_values, _ = torch.max(local_similarity, dim=1) # Shape: [batch_size, num_attributes]
        min_values, _ = torch.min(local_similarity, dim=1) # Shape: [batch_size, num_attributes]
                
        gama = max_values > self.args.ag_threshold
        similarity_aggregate = gama.float() * max_values + (1 - gama.float()) * min_values    
        
        
        final_similarity = (similarity_aggregate + global_similarity) / 2
        return self.agg_bn(final_similarity),logits_per_image
        
    
    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)
        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text


def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict, args, attr_num) -> CLIP:
    vit = "visual.proj" in state_dict
    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]#768
        vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size#224
    else:
        counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    model = CLIP(
        args,
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers, attr_num
    )
    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]
    convert_weights(model)
    model.load_state_dict(state_dict,strict=False)
    if vit:
        model.visual.init_region_classes()
    return model.eval()