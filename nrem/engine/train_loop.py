"""End-to-end joint training loop.

All losses (rec, view, dyn, var, cov) are active from epoch 0.
No two-stage warmup, no epoch-dependent loss gating.
"""
from __future__ import annotations

from typing import Dict, List
import torch
from tqdm import tqdm


def _clone_state(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _update_ema(ema_state: dict, model, decay: float) -> dict:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k not in ema_state:
                ema_state[k] = v.detach().clone()
                continue
            if torch.is_floating_point(v):
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach())
    return ema_state


class _EpochMetrics:
    """Detached, constant-memory batch means; one host transfer per report."""

    def __init__(self, device):
        self.device = device
        self.tensor_totals = {}
        self.host_totals = {}
        self.counts = {}

    def update(self, values):
        for key, value in values.items():
            if torch.is_tensor(value):
                value = value.detach().to(device=self.device, dtype=torch.float64)
                if value.numel() != 1:
                    raise ValueError(f'Training metric {key!r} must be scalar')
                value = value.reshape(())
                if key in self.tensor_totals:
                    self.tensor_totals[key].add_(value)
                else:
                    self.tensor_totals[key] = value.clone()
            else:
                # Other methods still return Python floats. Keep those on the
                # host rather than uploading every diagnostic scalar to CUDA.
                self.host_totals[key] = self.host_totals.get(key, 0.0) + float(value)
            self.counts[key] = self.counts.get(key, 0) + 1

    def means(self):
        if not self.counts:
            return {}
        totals = dict(self.host_totals)
        if self.tensor_totals:
            keys = list(self.tensor_totals)
            values = torch.stack([self.tensor_totals[k] for k in keys]).cpu().tolist()
            for key, value in zip(keys, values):
                totals[key] = totals.get(key, 0.0) + value
        return {key: totals[key] / count for key, count in self.counts.items()}


def train_epochs(method, loader, cfg: dict, device: str):
    tcfg      = cfg.get("train", {}) or {}
    epochs    = int(tcfg.get("epochs", 30))
    lr        = float(tcfg.get("lr", 5e-4))
    wd        = float(tcfg.get("weight_decay", 1e-5))
    grad_clip = float(tcfg.get("grad_clip", 5.0))
    use_ema   = bool(tcfg.get("use_ema", True))
    ema_decay = float(tcfg.get("ema_decay", 0.995))
    log_interval = int(tcfg.get("log_interval", 50))
    if log_interval < 0:
        raise ValueError('train.log_interval must be nonnegative (0 disables batch reports)')

    method.to(device)
    if hasattr(method, "before_training"):
        method.before_training(loader, device)
    if hasattr(method, "training_epoch"):
        custom_optimizers = (
            method.configure_optimizers(cfg) if hasattr(method, "configure_optimizers") else None
        )
        history: List[Dict] = []
        for ep in range(epochs):
            row = {"epoch": ep}
            row.update(method.training_epoch(loader, cfg, device, ep, custom_optimizers))
            row["ema_decay"] = 0.0
            print(row)
            history.append(row)
        return history, None, None
    optimizer = torch.optim.AdamW(method.parameters(), lr=lr, weight_decay=wd)
    ema_state = _clone_state(method) if use_ema else None
    history: List[Dict] = []

    for ep in range(epochs):
        if hasattr(method, "set_epoch"):
            method.set_epoch(ep)
        method.train()
        meters = _EpochMetrics(device)
        try:
            total_batches = len(loader)
        except (TypeError, AttributeError):
            total_batches = None
        pbar = tqdm(loader, desc=f"epoch {ep+1}/{epochs}", leave=False,
                    disable=not bool(tcfg.get("progress", True)))

        step = 0
        for step, batch in enumerate(pbar, 1):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            loss, logs = method.training_step(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(method.parameters(), grad_clip)
            optimizer.step()
            if use_ema:
                _update_ema(ema_state, method, ema_decay)
            meters.update({"loss": loss})
            meters.update(logs)
            if log_interval and (step % log_interval == 0 or step == total_batches):
                pbar.set_postfix({k: f"{v:.4f}" for k, v in meters.means().items()})

        row = {"epoch": ep}
        row.update(meters.means())
        if log_interval and total_batches is None and step and step % log_interval:
            pbar.set_postfix({k: f"{v:.4f}" for k, v in row.items() if k != "epoch"})
        row["ema_decay"] = ema_decay if use_ema else 0.0
        print(row)
        history.append(row)

    return history, optimizer, ema_state
