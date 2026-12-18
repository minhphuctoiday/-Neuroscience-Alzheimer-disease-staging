"""Peak memory and time of ONE training step per MIL model, on random bags of the configured shape (no data needed).

    python -m pipeline memprobe --config configs/oasis1.yaml --config configs/kaggle.yaml
    python -m pipeline memprobe ... --set train.batch_bags=8 --set train.chunk_size=8

A step = forward + weighted CE + backward + optimizer step, with the configured AMP, chunk size, checkpointing and
frozen stages, on (train.batch_bags, bags.train_slices, 3, S, S). On CUDA the peak is torch.cuda.max_memory_allocated
(tensors only: add ~0.5-1 GB for the CUDA context and the allocator cache). On CPU only the time is reported.
Run it on the Kaggle GPU before training to choose batch_bags / chunk_size; results -> output_dir/memprobe.json.
"""
from __future__ import annotations

import time

import torch

from pipeline.config import Cfg, load_config
from pipeline.models.factory import MIL_ARCHS, build_mil_model
from pipeline.seed import seed_everything
from pipeline.training.engine import autocast, make_optimizer, weighted_ce
from pipeline.utils import amp_enabled, resolve_device, write_json


def probe_model(cfg: Cfg, device, steps: int = 2, pretrained: bool = False) -> dict:
    seed_everything(cfg.seed, False)
    use_amp = amp_enabled(cfg.train.amp, device)
    n_classes = len(cfg.data.classes)
    model = build_mil_model(cfg, n_classes, pretrained=pretrained).to(device).train()
    opt = make_optimizer(model, cfg.train)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    b, n, s = int(cfg.train.batch_bags), int(cfg.bags.train_slices), int(cfg.preprocessing.image_size)
    x = torch.randn(b, n, 3, s, s, device=device)
    mask = torch.ones(b, n, dtype=torch.bool, device=device)
    y = torch.arange(b, device=device) % n_classes
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        with autocast(device, use_amp):
            out = model(x, mask)
        loss = weighted_ce(out["logits"], y, None)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    res = {"model": cfg.model.name, "device": str(device), "amp": use_amp, "batch_bags": b, "slices": n,
           "image_size": s, "chunk_size": int(cfg.train.chunk_size), "grad_checkpoint": bool(cfg.train.grad_checkpoint),
           "freeze": list(cfg.model.freeze), "seconds_per_step": round(min(times), 3),
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
           "trainable_M": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2)}
    if device.type == "cuda":
        res["peak_allocated_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        res["gpu"] = torch.cuda.get_device_name(0)
        res["gpu_total_GB"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    del model, opt, x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_memprobe(config_files, overrides, models=None, steps: int = 2, log=print) -> list:
    base = load_config(config_files, overrides)
    device = resolve_device(base.train.device)
    rows = []
    for name in models or list(MIL_ARCHS):
        cfg = load_config(config_files, list(overrides) + [f"model.name={name}"])
        try:
            row = probe_model(cfg, device, steps)
        except torch.cuda.OutOfMemoryError as e:  # report and go on with the next model
            row = {"model": name, "error": f"out of memory: {str(e).splitlines()[0]}"}
            if device.type == "cuda":
                torch.cuda.empty_cache()
        rows.append(row)
        log(row)
    write_json(base.path("output_dir") / "memprobe.json", rows)
    return rows
