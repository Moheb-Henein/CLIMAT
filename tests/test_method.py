"""Checks that the model does what the paper describes. Run from the repository root:

    python tests/test_method.py            # needs a GPU, the CLIP weights and the ViT-B/16 weights
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from batch_engine import compute_losses
from clip import clip
from clip.model import RegionLayout
from config import argument_parser
from loss.CE_loss import AsymmetricLoss
from models.base_block import TransformerClassifier
from train import build_criterion, set_trainable

LABELS = ["The weather is " + name for name in ("sunny", "cloudy", "foggy", "snowy", "moist", "rainy")]


def build(*options, seed=0):
    args = argument_parser().parse_args(["transient", *options])
    torch.manual_seed(seed)
    clip_model, _ = clip.load(args=args, name="ViT-L/14", device="cuda", attr_num=6)
    model = TransformerClassifier(args, clip_model, 6, LABELS).cuda()
    set_trainable(model, args.mmformer_update_parameters)
    set_trainable(clip_model, args.clip_update_parameters)
    return args, clip_model, model


def forward(clip_model, model, images):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits, similarity, _ = model(images, clip_model)
    return logits.float(), similarity


def test_layout_matches_paper():
    layout = RegionLayout(grid=16, prompt_num=50, div_num=4)
    assert layout.length == 311 and layout.patch_start == 55
    assert layout.class_pos == [0, 11, 22, 33, 44]
    assert layout.prompt_pos[0] == list(range(1, 11)) and layout.prompt_pos[4] == list(range(45, 55))
    assert layout.band_patches(1) == list(range(55 + 64, 55 + 128))
    equal = {2: [8, 8], 3: [5, 6, 5], 4: [4] * 4, 5: [3, 3, 4, 3, 3], 8: [2] * 8, 16: [1] * 16}
    for div, expected in equal.items():
        assert [last - first for first, last in RegionLayout(16, 50, div).bands] == expected
    # First and last patch row of every band with the paper's two-row overlap
    bands = {2: "0-8 7-15", 3: "0-5 4-11 10-15", 4: "0-4 3-8 7-12 11-15", 5: "0-3 2-6 5-10 9-13 12-15",
             8: "0-2 1-4 3-6 5-8 7-10 9-12 11-14 13-15",
             16: "0-1 0-2 1-3 2-4 3-5 4-6 5-7 6-8 7-9 8-10 9-11 10-12 11-13 12-14 13-15 14-15"}
    for div, expected in bands.items():
        layout = RegionLayout(16, 50, div, overlap_row=argument_parser().parse_args(["transient"]).overlap_row)
        assert " ".join(f"{first}-{last - 1}" for first, last in layout.bands) == expected
        assert len(set(layout.bands)) == div, "every band is different"
        assert sum(layout.prompt_counts) == 50 and layout.length == 50 + 1 + div + 256
        mask = layout.attention_mask()
        for region in range(div):
            allowed = sorted(layout.region_tokens(region) + layout.band_patches(region))
            for row in layout.region_tokens(region):
                assert (mask[row] == 0).nonzero().flatten().tolist() == allowed
            print(f"  Div {div:2d} region {region + 1:2d}: tokens {layout.region_tokens(region)[0]}-"
                  f"{layout.region_tokens(region)[-1]} see patch rows {layout.bands[region][0]}-{layout.bands[region][1] - 1}")
        free = layout.region_tokens(-1) + list(range(layout.patch_start, layout.length))
        assert (mask[free] == 0).all(), "global tokens and patches see everything"


def test_prompts_train_and_matter():
    images = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(1)).cuda()
    target = torch.rand(4, 6, generator=torch.Generator().manual_seed(2)).cuda()
    for output in ("carry", "discard"):
        args, clip_model, model = build("--vis_prompt_output", output)
        visual, text = clip_model.visual.transformer, clip_model.transformer
        logits, similarity = forward(clip_model, model, images)
        compute_losses(logits, similarity, target, build_criterion(args), args)[0].backward()
        for name, param in clip_model.named_parameters():
            assert param.requires_grad == (param.grad is not None), name
        for param, name in ((visual.prompt_deep, "visual prompts"), (text.prompt_text_deep, "text prompts"),
                            (clip_model.visual.part_class_embedding, "region class tokens")):
            per_token = param.grad.flatten(0, -2).abs().amax(-1)
            assert (per_token > 0).all(), f"{name}: some tokens get no gradient"
            print(f"  {output}: {name}: all {len(per_token)} tokens get gradient (largest {per_token.max():.2e})")
        model.eval()
        with torch.no_grad():
            before = forward(clip_model, model, images)[0]
            for param, name in ((visual.prompt_deep, "visual"), (text.prompt_text_deep, "text")):
                kept = param.clone()
                param.zero_()
                change = (forward(clip_model, model, images)[0] - before).abs().max().item()
                param.copy_(kept)
                assert change > 0, f"zeroing the {name} prompts changes nothing"
                print(f"  {output}: zeroing the {name} prompts changes the logits by up to {change:.4f}")


def test_region_sees_only_its_band():
    args, clip_model, _ = build()
    images = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(1)).cuda()
    layout, visual = clip_model.visual.transformer.layout, clip_model.visual
    changed = images.clone()
    changed[:, :, 5 * 14:7 * 14] = 0  # patch rows 5-6, which only region 2 covers
    outputs = []
    first_block = visual.transformer.resblocks[0]
    hook = first_block.register_forward_hook(lambda module, inputs, output: outputs.append(output.float()))
    with torch.no_grad():
        visual(images.half()), visual(changed.half())
    hook.remove()
    difference = (outputs[0] - outputs[1]).abs().amax(-1).flatten()
    for region in range(4):
        moved = difference[layout.region_tokens(region)]
        assert (moved > 0).all() if region == 1 else (moved == 0).all(), region
    assert difference[layout.class_pos[0]] > 0
    print("  changing patch rows 5-6 moves only the tokens of region 2 and the global tokens in layer 1")


def test_images_do_not_mix():
    args, clip_model, _ = build()
    generator = torch.Generator("cuda").manual_seed(3)
    classes = torch.randn(3, 5, 768, device="cuda", generator=generator)
    text = torch.randn(6, 768, device="cuda", generator=generator)
    changed = classes.clone()
    changed[2, 1:] = torch.randn(4, 768, device="cuda", generator=generator)  # regions of the last image only
    with torch.no_grad():
        before, after = (clip_model.forward_aggregate(x, text)[0] for x in (classes, changed))
        alone = torch.cat([clip_model.forward_aggregate(classes[i:i + 1], text)[0] for i in range(3)])
    assert torch.equal(before[:2], after[:2]) and not torch.equal(before[2], after[2])
    assert torch.allclose(before, alone, atol=1e-5), "scores must not depend on the other images"
    assert not clip_model.agg_bn.training and clip_model.agg_bn.num_batches_tracked == 0
    print("  regional scores are computed per image; agg_bn uses no batch statistics (scale and shift only)")


def test_ablations_change_one_thing():
    parts = {}
    for name, options in {"full": [], "no text prompt": ["--no-use_textprompt"],
                          "no region-aware": ["--no-use_div", "--no-use_vismask"],
                          "linear head": ["--no-use_mm_former"]}.items():
        args, clip_model, model = build(*options)
        logits, similarity = forward(clip_model, model, torch.randn(2, 3, 224, 224).cuda())
        assert logits.shape == similarity.shape == (2, 6)
        trained = sum(p.numel() for m in (model, clip_model) for p in m.parameters() if p.requires_grad)
        total = sum(p.numel() for m in (model, clip_model) for p in m.parameters())
        parts[name] = dict(blocks=len(getattr(model, "blocks", [])), text=clip_model.transformer.prompt_num,
                           visual=clip_model.visual.transformer.prompt_num,
                           regions=len(clip_model.visual.transformer.layout.bands),
                           mask=clip_model.visual.transformer.region_mask is not None)
        print(f"  {name}: {parts[name]}, trainable {trained:,} of {total:,} = {100 * trained / total:.3f}%")
    full = parts["full"]
    assert full == dict(blocks=2, text=16, visual=50, regions=4, mask=True)
    assert parts["no text prompt"] == {**full, "text": 0}
    assert parts["no region-aware"] == {**full, "regions": 0, "mask": False}
    assert parts["linear head"] == {**full, "blocks": 0}


def test_losses():
    args = argument_parser().parse_args(["transient"])
    logits, target = torch.randn(5, 6), torch.rand(5, 6)
    p = torch.sigmoid(logits)
    weight = 1 + 3 * (torch.exp(-(target - 0.35) ** 2 / (2 * 0.15 ** 2)) + torch.exp(-(target - 0.65) ** 2 / (2 * 0.15 ** 2)))

    def boundary_loss(prediction):
        error = (prediction - target).abs()
        return (weight * torch.where(error < 0.15, 0.5 * error ** 2 / 0.15, error - 0.075)).mean()

    similarity = torch.randn(5, 6)
    total, main, align = compute_losses(logits, similarity, target, build_criterion(args), args)
    assert torch.allclose(main, boundary_loss(p))
    assert torch.allclose(align, boundary_loss(similarity))
    assert torch.allclose(total, main + 0.5 * align)

    # Weight the loss object really uses: loss divided by the unweighted Smooth L1 of the same error
    criterion, measured = build_criterion(args), []
    for t in (0, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
        t = torch.full((1, 6), float(t))
        measured.append((criterion(t + 0.1, t) / (0.5 * 0.1 ** 2 / 0.15)).item())
    print("  measured boundary weight at targets 0, .2, .35, .5, .65, .8, 1:", [round(w, 2) for w in measured])
    assert torch.allclose(torch.tensor(measured)[[0, 2, 3, 4, 6]], torch.tensor([1.20, 4.41, 4.64, 4.41, 1.20]), atol=0.006)

    args = argument_parser().parse_args(["MLW"])
    target = (target > 0.5).float()
    shifted = (p - 0.05).clamp(min=0)
    expected = -(target * (1 - p) * p.log() + (1 - target) * shifted ** 1.5 * (1 - shifted).log()).mean()
    criterion = build_criterion(args)
    assert isinstance(criterion, AsymmetricLoss)
    assert torch.allclose(compute_losses(logits, logits, target, criterion, args)[2], expected, atol=1e-5)
    assert torch.allclose(compute_losses(logits, None, target, criterion, args)[1], expected, atol=1e-5)
    with torch.no_grad():
        criterion(logits, target)
        assert not torch.is_grad_enabled(), "the loss must not switch gradients back on"
    print("  both classification losses and the alignment loss equal the paper's equations")


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            check()
    print("All checks passed")
