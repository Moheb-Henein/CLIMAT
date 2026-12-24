import argparse

from tools.utils import time_str


def argument_parser():
    parser = argparse.ArgumentParser(description="attribute recognition",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("dataset", type=str, default="RAP1")
    
    parser.add_argument("--batchsize", type=int, default=64)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--experiment_name", type=str, default=time_str())
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--ag_threshold", type=float, default=0.5)
    parser.add_argument("--smooth_param", type=float, default=0.1)
    
    parser.add_argument("--loss_labels", action='store_true',help='Use only masked labels for loss, otherwise use all classes')
    parser.add_argument("--use_lmt", action='store_true',help='Use label partial label masking')

    parser.add_argument("--use_div", action='store_true')
    parser.add_argument("--use_vismask", action='store_true')
    parser.add_argument("--use_GL", action='store_true')    
    parser.add_argument("--use_textprompt", action='store_true')
    parser.add_argument("--use_mm_former", action='store_true')
    
    parser.add_argument("--mm_layers", type=int, default=1)
    
    parser.add_argument("--div_num", type=int, default=4)
    parser.add_argument("--overlap_row", type=int, default=2)
    parser.add_argument("--text_prompt", type=int, default=3)
    parser.add_argument("--vis_prompt", type=int, default=50)
    parser.add_argument("--vis_depth", type=int, default=24)
    parser.add_argument("--clip_lr", type=float, default=1e-3)
    parser.add_argument("--clip_weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=605)
    parser.add_argument("--mmformer_update_parameters", type=list, default=["word_embed", "visual_embed", "weight_layer", "bn", "norm","mlp"])
    parser.add_argument("--clip_update_parameters", type=list, default=["prompt_deep", "prompt_text_deep", "part_class_embedding", "agg_bn", "softmax_model"])

    parser.add_argument("--train_split", type=str, default="train", choices=['train', 'trainval'])
    parser.add_argument("--valid_split", type=str, default="val", choices=['test', 'val'])
    parser.add_argument("--test_split", type=str, default="test", choices=['test', 'val'])
    parser.add_argument("--early_stop", type=int, default=10)
    parser.add_argument("--loss_type", type=str, default="CE", choices=['CE', 'MSE', 'Huber', 'BoundaryWeightedMSE','ASL','BoundaryWeightedSmoothL1Loss','BoundaryWeightedClassWeightedLoss','BoundaryWeightedBCEClassWeightedLoss'])
    parser.add_argument("--loss_params", 
    type=lambda s: [float(item.strip()) for item in s.replace('(', '').replace(')', '').split(',')], 
    default=[0.5, 3.0, 0.15, 1.0], 
    help="Parameters for the loss function: (threshold, alpha, sigma, beta)")    
    parser.add_argument("--redirector", action='store_false')
    parser.add_argument("--save_freq", type=int, default=20)
    parser.add_argument("--augmentation", type=str, default="none", choices=['none', 'random_erasing'])
    parser.add_argument("--checkpoint", action='store_true') 
    parser.add_argument("--use_tta", action='store_true')
    return parser
