"""A token lens, written as functions that run inside an NDIF trace.

A lens here takes ``h``, the state entering one layer visit at the read position (a tensor of
shape [hidden]), and returns scores over the vocabulary ([vocabulary]). Everything in these
functions executes on NDIF; only the top ten token ids per visit are sent back.
"""


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def answer_lens(model, h, weights, name: str):
    """The answer lens: a trained low-rank correction of one visit's state ``h`` [hidden], then the
    model's own final norm and unembedding, as the logit lens applies them.

        logits = lm_head(norm(h + (h @ U) @ V.T + b))

    ``weights`` are the published tensors (``lenses.fetch``); ``name`` picks one lens in them, such
    as ``"qmark.v46"``. They arrive on the CPU, so each is moved to ``h``'s device first; the
    correction is computed in float32 and handed back in ``h``'s dtype.
    """
    U = weights[name + ".U"].to(h.device).float()
    V = weights[name + ".V"].to(h.device).float()
    b = weights[name + ".b"].to(h.device).float()
    x = h.float()
    corrected = x + (x @ U) @ V.T + b
    return logit_lens(model, corrected.to(h.dtype))


def coda_edit(h, weights, name: str):
    """The coda lens's trained edit of one visit's state ``h`` [hidden]:

        h + (h @ A) @ B + b          A [hidden, 32], B [32, hidden], b [hidden]

    The caller writes the result back at the same position and lets the model run its remaining
    coda layers and head, then reads the logits there. ``weights`` hold ``name + ".A"`` etc., sent
    with the request; each is moved to ``h``'s device, and the edit is computed in float32.
    """
    A = weights[name + ".A"].to(h.device).float()
    B = weights[name + ".B"].to(h.device).float()
    b = weights[name + ".b"].to(h.device).float()
    x = h.float()
    return (x + (x @ A) @ B + b).to(h.dtype)


def fuse(first: list[int], second: list[int], second_weight: float, k: int, offset: float = 2.0) -> list[int]:
    """One ranked list from two lenses' ranked lists at the same visit and position
    (reciprocal-rank fusion): a token scores 1 / (offset + rank) from ``first`` plus
    ``second_weight`` / (offset + rank) from ``second``. Runs locally, on token ids only."""
    score = {}
    for rank, token in enumerate(first):
        score[token] = score.get(token, 0.0) + 1.0 / (offset + rank)
    for rank, token in enumerate(second):
        score[token] = score.get(token, 0.0) + second_weight / (offset + rank)
    return sorted(score, key=lambda t: -score[t])[:k]


def junk_ids(tokenizer, vocab_size: int) -> list[int]:
    """Token ids that cannot name anything: no letter or digit (punctuation, whitespace, stray
    bytes) or chat markup such as ``<|content_thinking|>``. A fixed property of the tokenizer,
    the same for every question; it runs locally, and the ids travel in the request (~23 KB)."""
    junk = []
    for token_id, text in enumerate(tokenizer.batch_decode([[i] for i in range(vocab_size)])):
        if not any(ch.isalnum() for ch in text) or (text.startswith("<|") and text.endswith("|>")):
            junk.append(token_id)
    return junk


def top_tokens(scores, junk, k: int):
    """The ``k`` best token ids of ``scores`` [vocabulary], leaving out the ``junk`` ids, which
    would otherwise take top places at many visits (",", "\\n\\n", "<|content_thinking|>")."""
    scores = scores.float().index_fill(0, junk.to(scores.device), float("-inf"))
    return scores.topk(k).indices


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file and calls this at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())
