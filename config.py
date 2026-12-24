import argparse

from tools.utils import time_str


# Settings reported in the paper. They fill in every option that is not given on the command line.
PAPER_SETTINGS = {
    "transient": dict(lr=5e-4, weight_decay=0.05, clip_lr=1e-4, clip_weight_decay=0.01,
                      loss_type="BoundaryWeightedClassWeightedLoss", loss_params=[0.5, 3.0, 0.15, 0.15]),
    "MLW": dict(lr=5e-4, weight_decay=0.005, clip_lr=1e-3, clip_weight_decay=0.005,
                loss_type="ASL", loss_params=[1.5, 1.0]),
}

# Which parts of the two fusion blocks are trained, on top of the projections, norms and heads.
FUSION_TRAIN = {"norm": [], "mlp": ["mlp"], "all": ["blocks"]}
HEAD_PARAMETERS = ["word_embed", "visual_embed", "weight_layer", "linear_layer", "bn", "norm"]
PROMPT_PARAMETERS = ["prompt_deep", "prompt_text_deep", "part_class_embedding", "agg_bn", "softmax_model"]


def name_list(text):
    return [name.strip() for name in text.split(",") if name.strip()]


class ClimatParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        parsed, extra = super().parse_known_args(args, namespace)
        for name, value in PAPER_SETTINGS.get(parsed.dataset, PAPER_SETTINGS["transient"]).items():
            if getattr(parsed, name) is None:
                setattr(parsed, name, value)
        if parsed.mmformer_update_parameters is None:
            parsed.mmformer_update_parameters = HEAD_PARAMETERS + FUSION_TRAIN[parsed.fusion_train]
        return parsed, extra


def baseline_parser():
    """Options for the CLIP baselines, which use plain CLIP without any CLIMAT module."""
    parser = argument_parser()
    parser.set_defaults(batchsize=64, epoch=50, lr=1e-3, weight_decay=1e-4, clip_lr=1e-3, clip_weight_decay=1e-4,
                        early_stop=10, augmentation="none", vis_prompt=0, use_div=False, use_vismask=False,
                        use_GL=False, use_textprompt=False, use_mm_former=False)
    return parser


def argument_parser():
    parser = ClimatParser(description="CLIMAT weather attribute recognition",
                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("dataset", type=str, default="RAP1")
    
    parser.add_argument("--batchsize", type=int, default=128)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--experiment_name", type=str, default=time_str())
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--ag_threshold", type=float, default=0.5)
    parser.add_argument("--smooth_param", type=float, default=0.1)
    
    parser.add_argument("--loss_labels", action='store_true',help='Use only masked labels for loss, otherwise use all classes')
    parser.add_argument("--use_lmt", action='store_true',help='Use label partial label masking')

    parser.add_argument("--use_div", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_vismask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_GL", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_textprompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_mm_former", action=argparse.BooleanOptionalAction, default=True)
    
    parser.add_argument("--mm_layers", type=int, default=2)
    
    parser.add_argument("--div_num", type=int, default=4)
    parser.add_argument("--overlap_row", type=int, default=2, help="Patch rows shared by neighbouring regions")
    parser.add_argument("--text_prompt", type=int, default=16)
    parser.add_argument("--vis_prompt", type=int, default=50)
    parser.add_argument("--clip_lr", type=float, default=None)
    parser.add_argument("--clip_weight_decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=605)
    parser.add_argument("--fusion_train", choices=sorted(FUSION_TRAIN), default="mlp",
                        help="Trained parts of the fusion blocks: norms only, norms and MLPs, or everything")
    parser.add_argument("--mmformer_update_parameters", type=name_list, default=None,
                        help="Comma-separated parameter names to train; overrides --fusion_train")
    parser.add_argument("--clip_update_parameters", type=name_list, default=PROMPT_PARAMETERS)
    parser.add_argument("--vis_prompt_output", choices=["carry", "discard"], default="carry",
                        help="Keep the visual prompt tokens after layer 1 (VPT-shallow) or drop them")
    parser.add_argument("--text_prompt_visible", action=argparse.BooleanOptionalAction, default=True,
                        help="Let the end-of-text token attend to the text prompts")
    parser.add_argument("--class_weights", action=argparse.BooleanOptionalAction, default=False,
                        help="Multiply the boundary loss by negatives/positives per class")
    parser.add_argument("--smooth_l1_beta", type=float, default=0.15, help="Smooth L1 transition point")
    parser.add_argument("--align_loss", choices=["bce", "main"], default="main",
                        help="Alignment loss: the main classification loss, or binary cross-entropy")

    parser.add_argument("--train_split", type=str, default="train", choices=['train', 'trainval'])
    parser.add_argument("--valid_split", type=str, default="val", choices=['test', 'val'])
    parser.add_argument("--test_split", type=str, default="test", choices=['test', 'val'])
    parser.add_argument("--early_stop", type=int, default=15)
    parser.add_argument("--loss_type", type=str, default=None, choices=['MSE', 'Huber', 'BoundaryWeightedMSE','ASL','BoundaryWeightedSmoothL1Loss','BoundaryWeightedClassWeightedLoss','BoundaryWeightedBCEClassWeightedLoss'])
    parser.add_argument("--loss_params", 
    type=lambda s: [float(item.strip()) for item in s.replace('(', '').replace(')', '').split(',')], 
    default=None,
    help="Boundary loss: threshold,alpha,sigma,beta (peak offset). ASL: gamma_neg,gamma_pos")
    parser.add_argument("--redirector", action='store_false')
    parser.add_argument("--save_freq", type=int, default=20)
    parser.add_argument("--augmentation", type=str, default="random_erasing", choices=['none', 'random_erasing'])
    parser.add_argument("--checkpoint", action='store_true') 
    parser.add_argument("--use_tta", action='store_true')
    return parser
