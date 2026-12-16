"""Freeze the block-0 reader. Change patch count, palette, texture and neighbours."""
import argparse
import sys

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor

from visual_eval import PALETTE, REFERENCE, ROOT, load_cases, report, select, states
from visual_pilot import CHAT, MODEL_ID, collect
from visual_ridge import features, labels, ridge

CACHE = ROOT / "research/data/transfer-v1.pt"
VISIT = 44


def panel(processor):
    # Each position receives each label once. One repeated colour per image.
    palette = dict(red=(184, 38, 37), blue=(47, 90, 194), green=(38, 168, 84), yellow=(247, 211, 63),
                   black=(38, 38, 38), white=(229, 229, 229), orange=(228, 124, 49), purple=(158, 77, 187))
    rng = np.random.default_rng(82)
    order = rng.permutation(9) % 8
    inputs, gold = [], []
    for i in range(8):
        indices = (order + i) % 8
        rgb = np.array(list(palette.values()))[indices]
        tiles = rgb[:, None, None, :] + rng.normal(0, 14, (9, 40, 40, 1))
        image = tiles.reshape(3,3,40,40,3).transpose(0,2,1,3,4).reshape(120,120,3)
        image = Image.fromarray(image.clip(0,255).astype("uint8"))
        text = CHAT.format(processor.image_token + "\nDescribe this image.")
        t = dict(processor(text=text, images=[image], return_tensors="pt"))
        pos = (t["input_ids"][0] == processor.image_token_id).nonzero().flatten().tolist()
        if len(pos) != 9 or t["image_grid_thw"].tolist() != [[1,3,3]]:
            raise ValueError("unexpected grid")
        # Match processed patches to assigned colours, independent of the lens.
        pixels = t["pixel_values"].numpy().mean((1,2))
        if not np.all(np.corrcoef(pixels.T, rgb.T).diagonal(3) > .99):
            raise ValueError("pixel order changed")
        inputs.append((t, pos))
        gold.extend(list(PALETTE).index(list(palette)[k]) for k in indices)
    return inputs, torch.tensor(gold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    train = select(load_cases(), REFERENCE)
    x = features(states(train, VISIT), "block0")
    y = torch.nn.functional.one_hot(labels(train), len(PALETTE)).float()
    inputs, gold = panel(AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True))
    if not CACHE.exists():
        if not args.collect:
            raise SystemExit("Panel verified. Use --collect for eight new images.")
        from nnsight import TransformersModel
        sys.path.insert(0, str(ROOT))
        from runner.lens import visit_address
        model = TransformersModel(MODEL_ID)
        addresses = [(VISIT, *visit_address(model.config.text_config, VISIT))]
        saved = []
        for start in (0, 4):
            batch = collect(model, inputs[start:start+4], addresses)
            saved.extend(s[0][:, 1] for s, _ in batch)
        torch.save(dict(x=torch.cat(saved), gold=gold), CACHE)
    data = torch.load(CACHE, weights_only=True)
    if not torch.equal(data["gold"], gold) or data["x"].shape != (72, 2304):
        raise ValueError("Unexpected transfer cache")
    z = features(data["x"][:, None, :], "h")
    predictions = ridge(x, y, z).argmax(1)
    hits = (predictions == gold).view(8,9)
    # Compare to labels rotated one patch within the same picture.
    rotated = (predictions.view(8,9) == gold.view(8,9).roll(1,1))
    result = dict(n=gold.numel(), correct=hits.sum().item(), complete=hits.all(1).sum().item(),
                  rotated=rotated.sum().item(), by_image=hits.sum(1).tolist(),
                  by_color=dict(zip(PALETTE, torch.bincount(gold[predictions == gold], minlength=8).tolist())))
    print(result)
    report("transfer", result)


if __name__ == "__main__":
    main()
