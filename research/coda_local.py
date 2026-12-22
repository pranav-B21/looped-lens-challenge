"""The model's own last layers (18-23), its block mix, norm and unembedding, on this Mac, for single states.

    .venv/bin/python research/coda_local.py      # check them against readouts NDIF gave for the same states

Built from the public checkpoint in the Hugging Face cache with the installed model code. Every state is alone in its
sequence: no prompt and no other position, as a lens has it. The weights are frozen; gradients reach the state.
"""
import glob
import os
import re
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop import modeling_inkling2_loop as M

from kinds_score import Head

RENAME = [(r"^model\.llm\.", ""), (r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias"), (r"\.attn\.", ".self_attn."),
          (r"self_attn\.wq_du", "self_attn.q_proj.linear"), (r"self_attn\.wk_dv", "self_attn.k_proj.linear"), (r"self_attn\.wv_dv", "self_attn.v_proj.linear"),
          (r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv."), (r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv."),
          (r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias."), (r"self_attn\.wr_du", "self_attn.relative_position_bias.linear"),
          (r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm."), (r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm."),
          (r"self_attn\.wo_ud", "self_attn.o_proj.linear"), (r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj"), (r"self_attn\.attn_sink_proj", "self_attn.sink_proj"),
          (r"attn_sconv\.", "post_attention_convolution."), (r"mlp_sconv\.", "post_mlp_convolution."), (r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight"),
          (r"(convolution|sconv)\.static_w", r"\1.static_weight"), (r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight"),
          (r"mlp_norm", "post_attention_layernorm"), (r"attn_norm", "input_layernorm"), (r"(q|k|v)_input_norm", r"\1_input_layernorm")]
UNPADDED = AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True).text_config.unpadded_vocab_size
FULL = ("query", "mlp.gate", "convolution")  # kept in float32


def experts_forward(self, x, index, weight, chunk=48):
    """The experts' sum, as the model's own loop gives it, with the first ``chunk`` tokens of every expert in one product."""
    n, k = index.shape
    order = index.flatten().argsort(stable=True)
    expert, token, share = index.flatten()[order], torch.arange(n, device=x.device).repeat_interleave(k)[order], weight.flatten()[order]
    start = torch.searchsorted(expert, torch.arange(self.num_experts, device=x.device))
    slot = torch.arange(n * k, device=x.device) - start[expert]
    out = torch.zeros_like(x, dtype=torch.float32)
    first = slot < chunk
    e, s, t = expert[first], slot[first], token[first]
    packed = torch.zeros(self.num_experts, chunk, x.shape[1], dtype=x.dtype, device=x.device).index_put((e, s), x[t])
    made = self._apply_gate(packed @ self.gate_up_proj.transpose(1, 2)) @ self.down_proj.transpose(1, 2)
    out = out.index_add(0, t, (made[e, s] * share[first][:, None]).float())
    for i in expert[~first].unique().tolist():
        here = (expert == i) & ~first
        t = token[here]
        made = self._apply_gate(x[t] @ self.gate_up_proj[i].T) @ self.down_proj[i].T
        out = out.index_add(0, t, (made * share[here][:, None]).float())
    return out.to(x.dtype)


class Coda:
    def __init__(self, dev="mps", fast=True):
        path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/model-00001-of-00001.safetensors"))[0]
        config = AutoConfig.from_pretrained(os.path.dirname(path)).text_config
        config._attn_implementation = "eager"
        self.dev, self.layers = dev, {}
        unpack, weave = Inkling2LoopDequantizeExperts(), Interleave(dim=1)
        with safe_open(path, "pt") as f:
            keys = list(f.keys())
            for i in range(18, 24):
                with torch.device("meta"):
                    layer = (M.Inkling2LoopSlidingDecoderLayer if config.layer_types[i] == "hybrid_sliding" else M.Inkling2LoopFullDecoderLayer)(config, i)
                state = {"attention_input.query": f.get_tensor(f"model.llm.attn_res.attn_queries.{i - 1}"), "mlp_input.query": f.get_tensor(f"model.llm.attn_res.mlp_queries.{i}")}
                for key in keys:
                    if not key.startswith(f"model.llm.layers.{i}.") or ".experts." in key:
                        continue
                    name = key
                    for a, b in RENAME:
                        name = re.sub(a, b, name)
                    state[name.removeprefix(f"layers.{i}.")] = f.get_tensor(key)
                for source, target in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj")):
                    parts = {p: f.get_tensor(p) for p in (f"model.llm.layers.{i}.mlp.experts.{source}{end}" for end in ("", "_scale", "_amax", "_outer_scale_denominator")) if p in keys}
                    names = [f"model.llm.layers.{i}.mlp.experts.{source}{end}" for end in ("", "_scale", "_amax", "_outer_scale_denominator")]
                    made = unpack.convert(parts, names, ["w"])
                    state[f"mlp.experts.{target}"] = (weave.convert(made, ["w"], ["w"]) if target == "gate_up_proj" else made)["w"]
                state = {k: v.to(dev, torch.float32 if any(w in k for w in FULL) else torch.bfloat16) for k, v in state.items()}
                missing, extra = layer.load_state_dict(state, strict=False, assign=True)
                assert not missing and not extra, (i, missing, extra)
                if fast:
                    layer.mlp.experts.forward = experts_forward.__get__(layer.mlp.experts)
                self.layers[i] = layer.eval().requires_grad_(False)
            with torch.device("meta"):
                self.mix = M.Inkling2LoopBlockAttentionResidual(config)
            self.mix.load_state_dict({"query": f.get_tensor("model.llm.attn_res.output_query").to(dev)}, assign=True)
        self.mix.requires_grad_(False)

    def __call__(self, h, blocks, visit):
        """h [n, d], blocks [n, b, d] at a visit -> the state the model's norm would read [n, d], in float32."""
        h, blocks = h.to(torch.bfloat16)[:, None], blocks.to(torch.bfloat16)[:, None]
        zero = torch.zeros(1, 1, dtype=torch.long, device=h.device)
        for i in range(max(18, visit - 24), 24):
            new = self.layers[i](h, blocks, attention_mask=None, relative_distance=zero, conv_mask=None, position_ids=zero)
            if i % 6 == 0:
                blocks = torch.cat([blocks, h[:, :, None]], 2)
            h = new
        return self.mix(blocks, h)[0][:, 0].float()


@torch.no_grad()
def check(n=192):
    from kinds_collect import EDITS, EDITS4, RUNS, STORE, VISITS, blocks_at, fetch
    from exit_run import edited
    t = time.time()
    coda, head = Coda(), Head("mps")
    print("loaded", round(time.time() - t, 1), "s", flush=True)
    parts = [torch.load(f, weights_only=False) for f in sorted((STORE / "states").glob("*.pt"))]
    x, first, tops = (torch.cat([p[k] for p in parts]) for k in ("x", "first", "tops"))
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:n]
    x, first, tops = x[pick].to("mps"), first[pick].to("mps"), tops[pick]
    weights, v4 = fetch(EDITS), fetch(EDITS4)
    weights |= {f"X36.{k}": v4[f"X36.{k}"] for k in "UVc"}
    h = {v: x[:, i] for i, v in enumerate(VISITS)}
    for j, (visit, route, name) in enumerate(RUNS):
        if route != "coda":
            continue
        z = head.normed(coda(edited(h[visit], weights, name), blocks_at(h, first, visit), visit))
        mine = (z @ head.w.T)[:, :UNPADDED].topk(10).indices.cpu()  # NDIF's head has no padding rows
        same = torch.stack([torch.isin(a, b).float().mean() for a, b in zip(mine, tops[:, j, :10])]).mean()
        print(f"visit {visit} {name or 'no edit'}: same first word {(mine[:, 0] == tops[:, j, 0]).float().mean():.3f}, ten words shared {same:.3f}", flush=True)
    model_loop = M.Inkling2LoopExperts.forward
    e, g = coda.layers[20].mlp.experts, coda.layers[20].mlp.gate
    u = head.normed(h[44].float()).to(torch.bfloat16)
    _, share, index = g(u)
    a, b = e.forward(u, index, share).float(), model_loop(e, u, index, share).float()
    print("batched experts against the model's loop, relative gap", ((a - b).norm() / b.norm()).item())
    for size in (256,):
        s = h[24][:1].float().repeat(size, 1) + torch.randn(size, 2304, device="mps") * .1
        s.requires_grad_()
        b = blocks_at({k: v[:1].repeat(size, 1) for k, v in h.items()}, first[:1].repeat(size, 1, 1), 24)
        with torch.enable_grad():
            for k in range(4):
                if k == 1:
                    torch.mps.synchronize(); t = time.time()
                coda(s, b, 24).square().mean().backward()
        torch.mps.synchronize()
        print("one training pass through six layers,", size, "states:", round((time.time() - t) / 3, 2), "s; gradient finite", s.grad.isfinite().all().item(), "memory", round(torch.mps.driver_allocated_memory() / 1e9, 1), "GB")


if __name__ == "__main__":
    check()
