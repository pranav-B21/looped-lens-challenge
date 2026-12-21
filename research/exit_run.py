"""Run single states through the model's own last layers, on NDIF. Measurement only.

``edit`` is a published low-rank edit, h' = r (x + x U V + c) with x = h / r and r = rms(h). With
``edit=None`` the state goes in unchanged. Every state is alone in its sequence: no prompt, no other
position. ``route`` says which layers run:
    "coda"   straight to layers 18-23 (or the ones left, from a visit inside them)
    "block"  first finish the six-layer block the visit is in (no messages from the pass before), then 18-23
``decode`` "mix" ends with the model's final_input over the stored blocks; "own" reads the last state alone.
"""
import torch


def edited(h, weights, name):
    if name is None:
        return h
    u, v, c = (weights[f"{name}.{k}"].to(h.device).float() for k in "UVc")
    r = (h.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()
    x = h.float() / r
    return (r * (x + x @ u @ v + c)).to(h.dtype)


def run(model, h, blocks, visit, route, where, decode="mix"):
    """h [n, d], blocks [n, b, d] -> the 40 best token ids [n, 40]. ``where``: the GPU of each module."""
    lm = model.model.language_model
    layer = 6 + (visit - 6) % 12 if visit < 42 else visit - 24
    layers = list(range(layer, 24)) if layer >= 18 or route == "block" else list(range(18, 24))
    h, blocks = h[:, None], blocks[:, None]
    for i in layers:
        h, blocks = h.to(where[i]), blocks.to(where[i])
        zero = torch.zeros(1, 1, dtype=torch.long, device=where[i])
        new = lm.layers[i](h, blocks, attention_mask=None, relative_distance=zero, conv_mask=None, position_ids=zero)
        if i % 6 == 0:
            blocks = torch.cat([blocks, h[:, :, None]], 2)
        h = new
    if decode == "mix":  # the model's own mix of the last state and the stored blocks
        h = lm.final_input(blocks.to(where["mix"]), h.to(where["mix"]))[0]
    out = h.to(where["norm"])
    out = lm.norm(out).to(h.dtype).to(where["head"])
    return model.lm_head(out)[:, 0].float().topk(40).indices.cpu()
