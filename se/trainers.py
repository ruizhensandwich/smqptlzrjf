"""One training epoch, with or without a metric discriminator (used by train.py).

    Trainer            loss(model, noisy, clean) and one optimizer (the course example)
    MetricGANTrainer   MP-SENet recipe: the generator loss plus a discriminator that
                       learns to predict PESQ and is then used as a loss for the generator

Both keep their optimizer / scheduler (and discriminator) state for --resume.
The optimizer and the learning-rate schedule come from the config's "train"
settings: optimizer adam | adamw, scheduler plateau (halve when validation
PESQ stalls) | exponential (lr *= lr_gamma every epoch).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from se.arch.metric_discriminator import DISCRIMINATORS
from se.ema import WeightAverage
from se.losses import (LOSSES, METRIC_WEIGHT, MPSENET_WEIGHTS, TERM_LOSSES, compressed_magnitude,
                       mpsenet_terms, weighted)
from se.metrics import pesq_pair

ROOT = Path(__file__).resolve().parent.parent


def make_optimizer(params, t: dict):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t["optimizer"]]
    return cls(params, lr=t["lr"], betas=tuple(t["adam_betas"]), weight_decay=t["weight_decay"])


def make_scheduler(optimizer, t: dict):
    if t["scheduler"] == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=t["lr_gamma"])
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=t["lr_factor"], patience=t["lr_patience"],
        threshold=t["min_delta"], threshold_mode="abs", min_lr=t["min_lr"])


def set_train_scope(model, freeze=()) -> int:
    """Everything trains except the parameters whose name starts with one of `freeze`.

    A model that builds itself partly frozen (TF-Locoformer's wrapper) offers unfreeze(); the
    training scope is a training setting (train.freeze), not part of the model's settings, so
    the weights file and the config keep the same model_args. Returns the trainable count.
    """
    if hasattr(model, "unfreeze"):
        model.unfreeze()
    for prefix in freeze:
        hit = [p for n, p in model.named_parameters() if n.startswith(prefix)]
        if not hit:
            raise ValueError(f"train.freeze: no parameter name starts with {prefix!r}")
        for p in hit:
            p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Trainer:
    """One loss and one optimizer.

    train.accum_steps batches make one optimizer step (their gradients are summed, each loss
    divided by the number of batches in the group). The gradient clip, the cosine schedule and
    the weight average all act once per optimizer step, never per batch.
    """

    def __init__(self, model, cfg: dict, device, pool=None):
        self.model, self.device, self.t = model, device, cfg["train"]
        self.loss_fn = LOSSES[cfg["loss"]]
        # a loss with named terms: log each term, the level gain and the output RMS per epoch
        self.terms_fn, self.weights = None, None
        if cfg["loss"] in TERM_LOSSES and not cfg["discriminator"]:
            self.terms_fn, defaults = TERM_LOSSES[cfg["loss"]]
            self.weights = {**defaults, **cfg["loss_weights"]}
            if cfg["loss_weights"]:
                print(f"loss weights: {self.weights}", flush=True)
        self.optimizer = make_optimizer(model.parameters(), self.t)
        self.cosine = self.t["scheduler"] == "cosine"
        self.steps, self.total_steps = 0, 0         # optimizer steps done / planned (cosine)
        self.scheduler = None if self.cosine else make_scheduler(self.optimizer, self.t)
        if self.cosine:
            self._set_lr(self.lr_at(0))
        # running average of the weights (se/ema.py); it watches only, training is unchanged
        self.ema = WeightAverage(model, self.t["ema_decay"]) if self.t["ema_decay"] > 0 else None

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def lr_at(self, step: int) -> float:
        """Cosine schedule: the learning rate of optimizer step number `step` (0 = the first)."""
        base, low, warm = self.t["lr"], self.t["min_lr"], self.t["warmup_steps"]
        if step < warm:
            return base * (step + 1) / warm
        span = max(1, self.total_steps - warm)
        done = min(1.0, (step - warm) / span)
        return low + (base - low) * 0.5 * (1 + math.cos(math.pi * done))

    def plan(self, batches_per_epoch: int) -> None:
        """Tell the cosine schedule how many optimizer steps the whole run has."""
        self.total_steps = math.ceil(batches_per_epoch / self.t["accum_steps"]) * self.t["max_epochs"]
        if self.cosine:
            self._set_lr(self.lr_at(self.steps))

    def optimizer_step(self) -> float:
        """Clip, step, advance the schedule and the weight average. Returns the gradient norm
        before clipping (nan when nothing clips)."""
        norm = float("nan")
        if self.t["grad_clip"] > 0:
            norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.t["grad_clip"]))
        self.optimizer.step()
        self.steps += 1
        if self.cosine:
            self._set_lr(self.lr_at(self.steps))
        if self.ema is not None:
            self.ema.update(self.model)
        return norm

    def loss_and_stats(self, noisy, clean):
        """(loss, {name: mean over the batch}) with this run's loss weights."""
        if self.terms_fn is None:
            return self.loss_fn(self.model, noisy, clean), {}
        terms, aux = self.terms_fn(self.model, noisy, clean)
        stats = {**{k: v.item() for k, v in terms.items()},
                 **{k: float(v.mean()) for k, v in aux.items()}}
        return weighted(terms, self.weights), stats

    def train_epoch(self, loader) -> dict:
        self.model.train()
        accum, n_batches = self.t["accum_steps"], len(loader)
        self.plan(n_batches)
        total, sums, norms = 0.0, {}, []
        for i, (noisy, clean) in enumerate(loader):
            noisy, clean = noisy.to(self.device), clean.to(self.device)
            loss, stats = self.loss_and_stats(noisy, clean)
            if i % accum == 0:
                self.optimizer.zero_grad()
                group = min(accum, n_batches - i)       # the last group of an epoch may be short
            (loss if group == 1 else loss / group).backward()
            if (i + 1) % accum == 0 or i + 1 == n_batches:
                norms.append(self.optimizer_step())
            total += loss.item() * noisy.size(0)
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v * noisy.size(0)
        n = len(loader.dataset)
        out = {"train_loss": total / n, **{k: v / n for k, v in sums.items()}}
        if self.t["grad_clip"] > 0:
            out["grad_norm"] = float(np.mean(norms))
        return out

    def validation_loss(self, noisy, clean) -> torch.Tensor:
        return self.loss_fn(self.model, noisy, clean)

    def _step(self, scheduler, val_pesq: float) -> None:
        if scheduler is None:                       # cosine: stepped with the optimizer
            return
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_pesq)
        else:
            scheduler.step()

    def end_epoch(self, val_pesq: float) -> None:
        """val_pesq = the score weights are selected by (train.select_by)."""
        self._step(self.scheduler, val_pesq)

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "steps": self.steps,
                **({"ema": self.ema.state_dict()} if self.ema is not None else {})}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.steps = state.get("steps", 0)
        if self.ema is not None and state.get("ema") is not None:
            self.ema.load_state_dict(state["ema"])


class MetricGANTrainer(Trainer):
    """Per batch (as in MP-SENet's train.py):

    1. enhance the batch and measure the real PESQ-WB of each enhanced segment;
    2. discriminator step: D(clean, clean) -> 1 and D(clean, enhanced) -> (PESQ - 1) / 3.5
       (the second part is skipped when PESQ fails on a segment, e.g. one without speech);
    3. generator step: weighted magnitude, phase, complex, consistency and time losses
       plus METRIC_WEIGHT * (D(clean, enhanced) - 1)^2. The config's loss_weights replaces
       the weights it names (training only; the validation loss keeps the source's weights).
    """

    def __init__(self, model, cfg: dict, device, pool=None):
        super().__init__(model, cfg, device, pool)
        self.pool = pool
        self.weights = {**MPSENET_WEIGHTS, "metric": METRIC_WEIGHT, **cfg["loss_weights"]}
        if cfg["loss_weights"]:
            print(f"loss weights: {self.weights}", flush=True)
        self.disc = DISCRIMINATORS[cfg["discriminator"]]().to(device)
        if cfg["init_discriminator"]:       # published discriminator weights as the start
            start = torch.load(ROOT / cfg["init_discriminator"], map_location=device,
                               weights_only=True)
            self.disc.load_state_dict(start["state_dict"])
            print(f"discriminator starts from {cfg['init_discriminator']} ({start['source']})",
                  flush=True)
        self.optimizer_d = make_optimizer(self.disc.parameters(), self.t)
        self.scheduler_d = make_scheduler(self.optimizer_d, self.t)

    def _pesq(self, clean: torch.Tensor, audio: torch.Tensor):
        pairs = list(zip(clean.cpu().numpy(), audio.cpu().numpy()))
        scores = np.array(list(self.pool.map(pesq_pair, pairs)) if self.pool
                          else [pesq_pair(p) for p in pairs])
        if not np.all(np.isfinite(scores)):
            return None
        return torch.as_tensor((scores - 1) / 3.5, dtype=torch.float32, device=self.device)

    def train_epoch(self, loader) -> dict:
        self.model.train()
        self.disc.train()
        sums = {k: 0.0 for k in ("train_loss", "disc_loss", "metric", "mag", "pha", "com", "stft",
                                 "time", "train_pesq")}
        n_pesq = 0
        for noisy, clean in loader:
            noisy, clean = noisy.to(self.device), clean.to(self.device)
            b = noisy.size(0)
            ones = torch.ones(b, device=self.device)
            terms, aux = mpsenet_terms(self.model, noisy, clean)
            target = self._pesq(aux["clean"], aux["audio"].detach())

            self.optimizer_d.zero_grad()
            loss_d = F.mse_loss(self.disc(aux["clean_mag"], aux["clean_mag"]).flatten(), ones)
            if target is not None:
                loss_d = loss_d + F.mse_loss(
                    self.disc(aux["clean_mag"], aux["mag_hat"].detach()).flatten(), target)
                sums["train_pesq"] += float(target.mean() * 3.5 + 1) * b
                n_pesq += b
            loss_d.backward()
            self.optimizer_d.step()

            self.optimizer.zero_grad()
            metric = F.mse_loss(self.disc(aux["clean_mag"], aux["mag_hat"]).flatten(), ones)
            loss = weighted(terms, self.weights) + self.weights["metric"] * metric
            loss.backward()
            self.optimizer.step()
            if self.ema is not None:
                self.ema.update(self.model)

            sums["train_loss"] += loss.item() * b
            sums["disc_loss"] += loss_d.item() * b
            sums["metric"] += metric.item() * b
            for k, v in terms.items():
                sums[k] += v.item() * b
        n = len(loader.dataset)
        out = {k: v / n for k, v in sums.items() if k != "train_pesq"}
        out["train_pesq"] = sums["train_pesq"] / n_pesq if n_pesq else float("nan")
        return out

    def end_epoch(self, val_pesq: float) -> None:
        super().end_epoch(val_pesq)
        self._step(self.scheduler_d, val_pesq)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "discriminator": self.disc.state_dict(),
                "optimizer_d": self.optimizer_d.state_dict(),
                "scheduler_d": self.scheduler_d.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.disc.load_state_dict(state["discriminator"])
        self.optimizer_d.load_state_dict(state["optimizer_d"])
        self.scheduler_d.load_state_dict(state["scheduler_d"])


class MetricTermsTrainer(Trainer):
    """A loss of named terms (TF-Locoformer) plus the PESQ-predicting discriminator.

    The plain trainer's steps (gradient accumulation, clipping, cosine schedule, weight
    average) stay as they are; per batch this adds, as in MetricGANTrainer:
      discriminator step  D(clean, clean) -> 1 and D(clean, output) -> (PESQ - 1) / 3.5, on the
                          compressed STFT magnitudes of the clean speech and of alpha * output
                          (the level-corrected output the loss compares, se/losses.py);
      generator term      weight * (D(clean, output) - 1)^2 added to the loss.
    Two settings keep a new discriminator from disturbing start weights that are already good:
      train.disc_warmup_batches  before the generator's first step the discriminator alone
                                 trains that many batches on the start weights' outputs;
      train.metric_ramp_batches  the generator term's weight then rises linearly from 0.
    The discriminator has its own optimizer at train.disc_lr (constant).
    """

    def __init__(self, model, cfg: dict, device, pool=None):
        super().__init__(model, cfg, device, pool)
        self.pool = pool
        self.terms_fn, defaults = TERM_LOSSES[cfg["loss"]]
        self.weights = {**defaults, "metric": METRIC_WEIGHT, **cfg["loss_weights"]}
        print(f"loss weights: {self.weights}", flush=True)
        self.disc = DISCRIMINATORS[cfg["discriminator"]]().to(device)
        if cfg["init_discriminator"]:
            start = torch.load(ROOT / cfg["init_discriminator"], map_location=device,
                               weights_only=True)
            self.disc.load_state_dict(start["state_dict"])
            print(f"discriminator starts from {cfg['init_discriminator']} ({start['source']})",
                  flush=True)
        self.optimizer_d = make_optimizer(self.disc.parameters(),
                                          {**self.t, "lr": self.t["disc_lr"] or self.t["lr"]})
        self.warm_batches, self.metric_batches = 0, 0     # discriminator-only / generator batches
        self._pesq_sum, self._pesq_n = 0.0, 0

    def metric_weight(self) -> float:
        """The generator term's weight for the next batch (the ramp)."""
        ramp = self.t["metric_ramp_batches"]
        return self.weights["metric"] * (min(1.0, (self.metric_batches + 1) / ramp) if ramp else 1.0)

    def _pesq(self, clean: torch.Tensor, audio: torch.Tensor):
        pairs = list(zip(clean.cpu().numpy(), audio.cpu().numpy()))
        scores = np.array(list(self.pool.map(pesq_pair, pairs)) if self.pool
                          else [pesq_pair(p) for p in pairs])
        if not np.all(np.isfinite(scores)):
            return None
        self._pesq_sum += float(scores.sum())
        self._pesq_n += len(scores)
        return torch.as_tensor((scores - 1) / 3.5, dtype=torch.float32, device=self.device)

    def _discriminator_step(self, clean: torch.Tensor, audio: torch.Tensor):
        """One discriminator step on detached signals. -> (loss, compressed clean magnitude)."""
        clean, audio = clean.detach().float(), audio.detach().float()
        clean_mag, mag_hat = compressed_magnitude(clean), compressed_magnitude(audio)
        target = self._pesq(clean, audio)
        ones = torch.ones(clean.size(0), device=self.device)
        self.optimizer_d.zero_grad()
        loss_d = F.mse_loss(self.disc(clean_mag, clean_mag).flatten(), ones)
        if target is not None:
            loss_d = loss_d + F.mse_loss(self.disc(clean_mag, mag_hat).flatten(), target)
        loss_d.backward()
        self.optimizer_d.step()
        return loss_d.item(), clean_mag

    def warm_discriminator(self, loader) -> None:
        """The discriminator alone on the outputs of the weights as they are (no generator step)."""
        left = self.t["disc_warmup_batches"] - self.warm_batches
        if left <= 0:
            return
        self.model.eval()
        self.disc.train()
        total = 0.0
        while left > 0:
            for noisy, clean in loader:
                noisy, clean = noisy.to(self.device), clean.to(self.device)
                keep = {}
                with torch.no_grad():
                    self.terms_fn(self.model, noisy, clean, keep)
                total += self._discriminator_step(keep["clean"], keep["audio"])[0]
                self.warm_batches += 1
                left -= 1
                if left <= 0:
                    break
        print(f"discriminator warm-up: {self.warm_batches} batches, mean loss "
              f"{total / self.t['disc_warmup_batches']:.4f}", flush=True)

    def loss_and_stats(self, noisy, clean):
        keep = {}
        terms, aux = self.terms_fn(self.model, noisy, clean, keep)
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            loss_d, clean_mag = self._discriminator_step(keep["clean"], keep["audio"])
            mag_hat = compressed_magnitude(keep["audio"].float())
            ones = torch.ones(noisy.size(0), device=self.device)
            metric = F.mse_loss(self.disc(clean_mag, mag_hat).flatten(), ones)
        weight = self.metric_weight()
        self.metric_batches += 1
        stats = {**{k: v.item() for k, v in terms.items()},
                 **{k: float(v.mean()) for k, v in aux.items()},
                 "metric": metric.item(), "disc_loss": loss_d, "metric_weight": weight}
        own = {k: v for k, v in self.weights.items() if k != "metric"}
        return weighted(terms, own) + weight * metric, stats

    def train_epoch(self, loader) -> dict:
        self.warm_discriminator(loader)
        self.disc.train()
        self._pesq_sum, self._pesq_n = 0.0, 0
        out = super().train_epoch(loader)
        out["train_pesq"] = self._pesq_sum / self._pesq_n if self._pesq_n else float("nan")
        return out

    def state_dict(self) -> dict:
        return {**super().state_dict(), "discriminator": self.disc.state_dict(),
                "optimizer_d": self.optimizer_d.state_dict(),
                "warm_batches": self.warm_batches, "metric_batches": self.metric_batches}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.disc.load_state_dict(state["discriminator"])
        self.optimizer_d.load_state_dict(state["optimizer_d"])
        self.warm_batches, self.metric_batches = state["warm_batches"], state["metric_batches"]


def build_trainer(model, cfg: dict, device, pool=None) -> Trainer:
    if not cfg["discriminator"]:
        return Trainer(model, cfg, device, pool)
    kind = MetricTermsTrainer if cfg["loss"] in TERM_LOSSES else MetricGANTrainer
    return kind(model, cfg, device, pool)
