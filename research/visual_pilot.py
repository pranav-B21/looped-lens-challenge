"""Small, fixed Inkling image experiment. Default mode checks inputs offline.

Use --collect for NDIF. Only synthetic inputs and patch positions go to NDIF.
Labels, activations and diagnostics stay in the ignored research/data directory.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import torch

from make_questions import CHAT, MODEL_ID

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/phase2/visual-v1"
VISITS = (12, 24, 36, 42, 43, 44, 45, 46, 47)
PALETTE = dict(red="#ef2424", blue="#1945ed", green="#14952d", yellow="#ffe42d",
               black="#101010", white="#fafafa", orange="#ff8511", purple="#9122cb")


def fixtures():
    """Two rows of two 40px patches, labels in processor order."""
    names = list(PALETTE)

    def grid(group, i, labels, prefix=""):
        image = Image.new("RGB", (80, 80))
        for j, name in enumerate(labels):
            x, y = j % 2 * 40, j // 2 * 40
            rgb = Image.new("RGB", (1, 1), PALETTE[name]).getpixel((0, 0))
            if group not in ("solid", "mosaic"):
                rgb = tuple(round(v * .92 + 9) for v in rgb)
            image.paste(rgb, (x, y, x + 40, y + 40))
        return group, i, image, labels, prefix

    for i, name in enumerate(names):
        yield grid("solid", i, [name] * 4)
    for i in range(8):
        yield grid("mosaic", i, [names[(i + k) % 8] for k in (0, 2, 5, 7)])
    for group in ("vertical", "horizontal", "prefix"):
        for i in range(4 if group == "prefix" else 8):
            a, b = names[i], names[i ^ 1]
            labels = [a, a, b, b] if group == "horizontal" else [a, b, a, b]
            yield grid(group, i, labels, "Describe the colors.\n" if group == "prefix" else "")
    for i, shape in enumerate(("circle", "square", "triangle", "diamond")):
        image = Image.new("RGB", (120, 120), "white")
        draw = ImageDraw.Draw(image)
        if shape == "circle":
            draw.ellipse((7, 7, 112, 112), fill="black")
        elif shape == "square":
            draw.rectangle((7, 7, 112, 112), fill="black")
        elif shape == "triangle":
            draw.polygon([(60, 7), (7, 112), (112, 112)], fill="black")
        else:
            draw.polygon([(60, 7), (7, 60), (60, 112), (112, 60)], fill="black")
        yield "shape", i, image, [shape], ""


def prepare(processor):
    cases = []
    for group, i, image, labels, prefix in fixtures():
        text = CHAT.format(prefix + processor.image_token + "\nDescribe this image.")
        tensors = dict(processor(text=text, images=[image], return_tensors="pt"))
        positions = (tensors["input_ids"][0] == processor.image_token_id).nonzero().flatten().tolist()
        side = image.width // 40
        if tensors["image_grid_thw"].tolist() != [[1, side, side]] or len(positions) != side**2:
            raise ValueError("Unexpected patch grid")
        if group == "shape":
            positions = [positions[4]]
        else:
            # Verify raster order on the processed pixels, even on swapped tiles.
            pixels = tensors["pixel_values"].float().mean((1, 2))
            expected = torch.tensor([image.getpixel((x, y)) for y in (20, 60) for x in (20, 60)])
            if not torch.equal(pixels.argsort(dim=0, stable=True), expected.argsort(dim=0, stable=True)):
                raise ValueError("Unexpected patch order")
        key = f"{group}-{i}"
        digest = sha256(image.tobytes() + repr((text, positions, VISITS, labels, MODEL_ID)).encode()).hexdigest()
        cases.append((dict(key=key, group=group, labels=labels, digest=digest), tensors, positions))
    return cases


def collect(model, batch, addresses):
    import nnsight

    with model.session(remote=True):
        results = []
        for tensors, positions in batch:
            with model.trace(tensors) as tracer:
                states = []
                for visit, layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        h = given[0][0, positions].detach()
                        blocks = given[1][0, positions].detach()
                        states.append(torch.cat([h.cpu().unsqueeze(1), blocks.cpu()], dim=1))
                        if visit == 44:
                            scores = model.lm_head(model.model.language_model.norm(h))
                            check = scores.float().topk(10).indices.cpu()
            results.append((states, check))
        results = nnsight.save(results)
    return results


def main():
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    cases = prepare(AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True))
    print(f"{len(cases)} images, {sum(len(p) for _, _, p in cases)} positions, visits {VISITS}", flush=True)
    if not args.collect:
        return
    sys.path.insert(0, str(ROOT))
    from runner.lens import visit_address
    from nnsight import TransformersModel

    DATA.mkdir(parents=True, exist_ok=True)
    pending = []
    for meta, tensors, positions in cases:
        path = DATA / (meta["key"] + ".pt")
        if path.exists():
            if torch.load(path, weights_only=True)["digest"] != meta["digest"]:
                raise ValueError(f"Stale cache at {path}")
        else:
            pending.append((meta, tensors, positions))
    if not pending:
        return
    model = TransformersModel(MODEL_ID)
    addresses = [(v, *visit_address(model.config.text_config, v)) for v in VISITS]
    # Bounded requests and atomic, resumable per-image caches.
    while pending:
        count = 4 if any(m["group"] == "shape" for m, _, _ in pending[:8]) else 8
        part, pending = pending[:count], pending[count:]
        results = collect(model, [(t, p) for _, t, p in part], addresses)
        for (meta, _, positions), (states, check) in zip(part, results, strict=True):
            by_visit = dict(zip(VISITS, states, strict=True))
            for x in states:
                if x.shape[::2] != (len(positions), 2304) or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid state in {meta['key']}")
            path = DATA / (meta["key"] + ".pt")
            torch.save(dict(**meta, states=by_visit, check=check), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        print(f"Saved through {part[-1][0]['key']}, {len(pending)} remaining", flush=True)


if __name__ == "__main__":
    main()
