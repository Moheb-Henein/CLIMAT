import torch.nn as nn
import torch
from clip import clip
from models.vit import *
from tools.function import custom_replace
from config import argument_parser
parser = argument_parser()
args = parser.parse_args()
class PerceptionMaskTransformerClassifier(nn.Module):
    def __init__(self, tokenizer, attr_num, attributes,negative_attributes=None, dim=1024, pretrain_path='jx_vit_base_p16_224-80ecf9dd.pth',use_lmt = False):
        super().__init__()
        # super().__init__()
        self.use_lmt = use_lmt
        self.attr_num = attr_num
        # print(f'clip visual output dim {clip_model.visual.output_dim}')
        # self.word_embed = nn.Linear(clip_model.visual.output_dim, dim)
        # self.visual_embed = nn.Linear(clip_model.visual.output_dim, dim)
        # self.clip_model=clip_model
        self.known_label_lt = nn.Embedding(3, dim, padding_idx=0).to("cuda")
        vit = vit_base()
        # vit.load_param(pretrain_path)
        self.norm = vit.norm
        self.weight_layer = nn.ModuleList([nn.Linear(dim, 1) for i in range(self.attr_num)])
        self.dim = dim
        self.text = tokenizer(attributes).to("cuda")
        # if negative_attributes!=None:
        #     self.negative_text = clip.tokenize(negative_attributes).to("cuda")
        self.bn = nn.BatchNorm1d(self.attr_num)
        fusion_len = self.attr_num + 257 + args.vis_prompt
        if not args.use_mm_former :
            print('Without MM-former, Using MLP Instead')
            self.linear_layer = nn.Linear(fusion_len, self.attr_num)
        else:
            self.blocks = vit.blocks[-args.mm_layers:]
        self.known_label_lt.apply(weights_init)
        # self.word_embed.apply(weights_init)
        # self.visual_embed.apply(weights_init)
        # self.weight_layer.apply(weights_init)
        
    def forward(self,imgs,clip_model, mask,clip_model_vit):
        b_s=imgs.shape[0]
        # print(mask)
        clip_image_features= clip_model_vit.forward_features(imgs, strip_cls_token=True)  # pass layer_idx=<idx> to get a specific layer's output!
        # clip_image_features= clip_model.encode_image(imgs).unsqueeze(0).permute(1,0,2)
        # clip_model.encode_image(imgs)
        text_features = clip_model.encode_text(self.text).to("cuda").float()
        # print(f'clip_image_features shape:{clip_image_features.shape}')
        # if args.use_div:
        #     final_similarity,logits_per_image = self.clip_model.forward_aggregate(all_class,text_features)
        # else : 
        final_similarity = None
    
        # textual_features = self.word_embed(text_features).expand(b_s, self.attr_num, self.dim)
        # textual_features = text_features.expand(b_s, self.attr_num, self.dim)
        # textual_features = text_features.repeat(b_s,1,1).cuda()
        textual_features = text_features.repeat(b_s,1,1).cuda()

        # print(f'textual_features shape:{textual_features.shape}')

        if self.use_lmt:
            # print(mask.size())
            # Convert mask values to positive integers for nn.Embedding
            label_feat_vec = custom_replace(mask,0,1,2).long()
            # print(torch.unique(label_feat_vec))

            # Get state embeddings
            # state_embeddings = self.known_label_lt(label_feat_vec).expand(b_s, self.attr_num, self.dim)
            state_embeddings = self.known_label_lt(label_feat_vec)
            # print(f'State embed:{torch.unique(state_embeddings)}')
            # print(f'state_embeddings shape:{state_embeddings.shape}')
            # Add state embeddings to label embeddings
            # textual_features = textual_features.clone()
            textual_features += state_embeddings
            # print(f'Label + State embed:{torch.unique(init_label_embeddings)}')
        # print(f'textual_features after adding state shape:{textual_features.shape}',f'clip_image_features shape:{clip_image_features.shape} ')
        # x = torch.cat([textual_features, self.visual_embed(clip_image_features.float())], dim=1)
        x = torch.cat([textual_features, clip_image_features.float()], dim=1)

        # print(textual_features.shape,x.shape)    
        x = self.norm(x)
        # print(x.shape)
        if args.use_mm_former:
            for blk in self.blocks:
                x = blk(x)
        else :# using linear layer fusion
            x = x.permute(0, 2, 1)
            x= self.linear_layer(x)
            x = x.permute(0, 2, 1)
        # print(x.shape)
        # x = self.norm(x)
        logits = torch.cat([self.weight_layer[i](x[:, i, :]) for i in range(self.attr_num)], dim=1)
        bn_logits = self.bn(logits)
        
        
        return bn_logits,final_similarity
    
# def custom_replace(tensor,on_neg_1,on_zero,on_one):
#         res = tensor.clone()
#         res[tensor==-1] = on_neg_1
#         res[tensor==0] = on_zero
#         res[tensor==1] = on_one
#         return res

def weights_init(module):
    """ Initialize the weights """
    if isinstance(module, (nn.Linear, nn.Embedding)):
        stdv = 1. / math.sqrt(module.weight.size(1))
        module.weight.data.uniform_(-stdv, stdv)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.uniform_(-stdv, stdv)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)