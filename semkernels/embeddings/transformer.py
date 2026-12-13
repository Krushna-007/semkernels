# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Transformer utilities: fine-tuning for sequence classification and pooled embeddings.

Used for the BERT parts of TWK (Algorithm 3: "Fine-tune pre-trained BERT model E on D", then
``E_doc[d] = Average(E(tokens in d))`` from the last hidden layer, Eq. 2) and of STK (the
[CLS] vector, ``pooling="cls"``).  Needs ``pip install semkernels[transformers]``.

To avoid label leakage the classifier is fine-tuned on the *training* documents of the current
split only; embeddings are then extracted for all documents.

CPU-friendly options (all configurable): bf16 autocast (AMX on recent Xeons), length-grouped
batching with dynamic padding, optional frozen input embeddings and optional disabled dropout.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from .._utils import SEED, get_logger, set_seed, slug

log = get_logger("semkernels.transformer")


@dataclass
class FinetuneConfig:
    """Settings for fine-tuning a transformer encoder on the training labels."""
    model_name: str = "bert-base-uncased"
    max_length: int = 256
    epochs: int = 2
    batch_size: int = 16
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    disable_dropout: bool = True
    freeze_embeddings: bool = True
    bf16: bool = True
    seed: int = SEED
    # split every batch into this many micro-batches (same effective batch size, less memory)
    grad_accum: int = 1
    # freeze the embedding block and the bottom N encoder layers (0 = full fine-tuning)
    freeze_layers: int = 0
    # pad every (micro-)batch to a multiple of this many tokens: bounds the number of distinct
    # tensor shapes (memory growth of the CPU kernels/allocator); masked, so outputs are unchanged
    pad_multiple: int = 1

    def tag(self) -> str:
        """Short string identifying these settings, used in cache file names."""
        t = f"{slug(self.model_name)}_L{self.max_length}_e{self.epochs}_bs{self.batch_size}_lr{self.lr:g}"
        if self.disable_dropout:
            t += "_nodrop"
        if self.freeze_embeddings:
            t += "_frzemb"
        if self.grad_accum > 1:
            t += f"_ga{self.grad_accum}"
        if self.freeze_layers:
            t += f"_fl{self.freeze_layers}"
        if self.pad_multiple > 1:
            t += f"_pm{self.pad_multiple}"
        if not self.bf16:
            t += "_fp32"
        if self.seed != SEED:
            t += f"_s{self.seed}"
        return t

    def to_dict(self) -> dict:
        """The settings as a plain dict."""
        return asdict(self)


def fast_bf16() -> bool:
    """True if bf16 autocast is hardware-accelerated (bf16 CUDA GPU, or a CPU with AMX / AVX512-BF16).

    On CPUs without these instructions bf16 is emulated and ~3x slower than fp32, so fp32 is used.
    """
    import torch

    if torch.cuda.is_available():
        return bool(torch.cuda.is_bf16_supported())
    try:
        with open("/proc/cpuinfo") as fh:
            flags = fh.read()
        return "amx_bf16" in flags or "avx512_bf16" in flags
    except OSError:
        return False


def _rss_gb() -> float:
    """Current resident set size of this process in GB (Linux; 0 elsewhere)."""
    try:
        import os

        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError):
        return 0.0


def _encoder_layers(model) -> list:
    """The stack of transformer blocks (BERT/RoBERTa/DeBERTa: encoder.layer; DistilBERT: transformer.layer)."""
    base = model.base_model
    for path in ("encoder.layer", "transformer.layer"):
        obj = base
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return list(obj)
        except AttributeError:
            continue
    raise ValueError(f"cannot locate encoder layers of {type(model).__name__}")


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device, enabled: bool):
    import torch

    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def _tokenize(tokenizer, texts, max_length: int) -> list[list[int]]:
    enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=False)
    return enc["input_ids"]


def _collate(seqs: list[list[int]], pad_id: int, device, pad_multiple: int = 1):
    import torch

    L = max(len(s) for s in seqs)
    if pad_multiple > 1:
        L = int(math.ceil(L / pad_multiple) * pad_multiple)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


def _length_grouped_batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator, mega: int = 50):
    """Random batches of similar-length sequences (as HF ``group_by_length``) to minimise padding."""
    perm = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(perm), batch_size * mega):
        chunk = perm[s : s + batch_size * mega]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches.extend(chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def load_classifier(model_name: str, num_labels: int, multilabel: bool = False, disable_dropout: bool = False):
    """Load a pretrained encoder with a sequence-classification head, and its tokenizer."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification" if multilabel else "single_label_classification",
    )
    if disable_dropout:
        for key, value in config.to_dict().items():
            if "dropout" in key and isinstance(value, float):
                setattr(config, key, 0.0)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # transformers>=5 loads checkpoints in their stored dtype by default; keep fp32 master weights
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config, dtype=torch.float32)
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def finetune(texts, labels: np.ndarray, cfg: FinetuneConfig, multilabel: bool = False, log_every: int = 50):
    """Fine-tune ``cfg.model_name`` for (multi-label) sequence classification on ``texts``."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    set_seed(cfg.seed)
    device = _device()
    num_labels = labels.shape[1] if multilabel else int(labels.max()) + 1
    model, tokenizer = load_classifier(cfg.model_name, num_labels, multilabel, cfg.disable_dropout)
    model.to(device)
    if cfg.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    if cfg.freeze_layers:
        for module in [model.base_model.embeddings] + _encoder_layers(model)[: cfg.freeze_layers]:
            for p in module.parameters():
                p.requires_grad_(False)

    seqs = _tokenize(tokenizer, texts, cfg.max_length)
    lengths = np.array([len(s) for s in seqs])
    y = torch.tensor(labels, dtype=torch.float32 if multilabel else torch.long)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias")
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in params if not any(nd in n for nd in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in params if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    try:
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr, fused=True)
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    steps_per_epoch = math.ceil(len(seqs) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)

    rng = np.random.default_rng(cfg.seed)
    model.train()
    step, t0, tokens_seen, running = 0, time.time(), 0, []
    log.info("fine-tuning %s on %d docs: %d epochs x %d steps (%s)", cfg.model_name, len(seqs), cfg.epochs, steps_per_epoch, device)
    micro = max(1, math.ceil(cfg.batch_size / max(1, cfg.grad_accum)))
    for epoch in range(cfg.epochs):
        for batch in _length_grouped_batches(lengths, cfg.batch_size, rng):
            batch_loss = 0.0
            for k in range(0, len(batch), micro):  # gradient accumulation over micro-batches
                mb = batch[k : k + micro]
                ids, mask = _collate([seqs[i] for i in mb], tokenizer.pad_token_id, device, cfg.pad_multiple)
                with _autocast(device, cfg.bf16):
                    out = model(input_ids=ids, attention_mask=mask, labels=y[mb].to(device))
                loss = out.loss * (len(mb) / len(batch))  # mean over the full batch
                loss.backward()
                batch_loss += float(loss.detach())
                tokens_seen += int(mask.sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running.append(batch_loss)
            if step % log_every == 0 or step == total:
                el = time.time() - t0
                log.info(
                    "  epoch %d step %d/%d loss %.4f | %.0f tok/s | elapsed %.1f min, eta %.1f min | rss %.1f GB",
                    epoch + 1, step, total, np.mean(running[-log_every:]), tokens_seen / el, el / 60, el / step * (total - step) / 60, _rss_gb(),
                )
    model.eval()
    return model, tokenizer


def encode(model, tokenizer, texts, max_length: int, batch_size: int = 32, bf16: bool = True, with_logits: bool = False,
           pooling: str = "mean"):
    """Pooled last-layer embeddings and, optionally, classifier logits.

    ``pooling="mean"`` averages the token embeddings (TWK paper, Eq. 2);
    ``pooling="cls"`` takes the [CLS] vector (STK paper)."""
    if pooling not in ("mean", "cls"):
        raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")
    import torch

    device = next(model.parameters()).device
    seqs = _tokenize(tokenizer, texts, max_length)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    emb, logits = None, None
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(seqs), batch_size):
            b = order[s : s + batch_size]
            ids, mask = _collate([seqs[i] for i in b], tokenizer.pad_token_id, device)
            with _autocast(device, bf16):
                if with_logits:
                    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                    hidden = out.hidden_states[-1]
                else:
                    hidden = model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(torch.float32)
            if pooling == "cls":
                pooled = hidden[:, 0].float().cpu().numpy()
            else:
                pooled = ((hidden.float() * m).sum(1) / m.sum(1).clamp(min=1.0)).cpu().numpy()
            if emb is None:
                emb = np.zeros((len(seqs), pooled.shape[1]), dtype=np.float32)
            emb[b] = pooled
            if with_logits:
                lg = out.logits.float().cpu().numpy()
                if logits is None:
                    logits = np.zeros((len(seqs), lg.shape[1]), dtype=np.float32)
                logits[b] = lg
    return (emb, logits) if with_logits else emb


def pretrained_embeddings(model_name: str, texts, max_length: int = 256, batch_size: int = 32, bf16: bool | None = None,
                          pooling: str = "mean") -> np.ndarray:
    """Frozen pre-trained encoder -> pooled last hidden layer."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(_device())
    t0 = time.time()
    emb = encode(model, tokenizer, texts, max_length=max_length, batch_size=batch_size, bf16=fast_bf16() if bf16 is None else bf16, pooling=pooling)
    log.info("encoded %d docs with %s in %.1f min", len(texts), model_name, (time.time() - t0) / 60)
    return emb
