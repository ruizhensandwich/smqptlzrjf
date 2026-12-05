"""Experiment configuration: one JSON file per experiment under configs/.

A config names the model and its settings, the loss, and the training
settings. Missing keys take the defaults below (the course notebook's
example), unknown keys are an error so that a typo never goes unnoticed.

    {"model": "mask_cnn",
     "model_args": {"n_fft": 512, "hop": 128, "hidden_channels": [64, 64], "kernel_sizes": [5, 3, 1]},
     "loss": "log_mag_l1",
     "discriminator": "",
     "data": {"segment_seconds": 0, "remix_prob": 0, ...},
     "train": {"seed": 42, "batch_size": 16, "lr": 0.001, ...}}

`--set train.lr=0.0005` style overrides go through apply_overrides.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

TRAIN_DEFAULTS = {
    "seed": 42,
    "batch_size": 16,
    "lr": 1e-3,
    "adam_betas": [0.9, 0.999],
    "weight_decay": 0.0,
    "max_epochs": 200,        # longest run
    "min_epochs": 30,         # no early stop before this
    "patience": 20,           # epochs without a MIN_DELTA validation PESQ gain before stopping
    "min_delta": 0.001,
    "lr_factor": 0.5,         # ReduceLROnPlateau on validation PESQ
    "lr_patience": 5,
    "min_lr": 1e-5,
    "save_every_epoch": True,          # keep epoch_NNNN.pt of every epoch (any epoch can be chosen later)
    "save_epochs": [10, 20, 40, 80],   # epochs kept when save_every_epoch is false
    "num_workers": 0,
    "optimizer": "adam",      # adam | adamw
    "scheduler": "plateau",   # plateau (lr_factor, lr_patience, min_lr) | exponential (lr_gamma)
                              # | cosine (per optimizer step: warmup_steps, then lr -> min_lr at
                              # the last step of max_epochs)
    "warmup_steps": 0,        # cosine: optimizer steps of linear rise from lr / warmup_steps to lr
    "grad_clip": 0.0,         # > 0: clip the gradient's total norm to this before every step
    "accum_steps": 1,         # batches whose gradients are summed for one optimizer step; the
                              # schedule and the weight average count optimizer steps
    "freeze": [],             # parameter name prefixes that do not train, e.g. ["separator.conv"]
                              # (TF-Locoformer's input convolution). Everything else trains.
    "grad_checkpoint": False, # recompute block activations in the backward pass instead of
                              # keeping them (less GPU memory, more time; the model must offer it)
    "lr_gamma": 0.99,         # exponential: lr *= lr_gamma after every epoch
    "val_batch_size": 0,      # 0 = batch_size
    # The score that picks best.pt, stops early and drives the plateau schedule: the mean of
    # the mean PESQ-WB of these sets. "validation" | "newnoise" | "hard:newlow" (split:subset,
    # subset = noise_difficulty in that split's samples.csv) | "lowband:esc_low" ...
    "select_by": ["validation"],
    "ema_decay": 0.0,         # > 0: also keep a running average of the weights (se/ema.py)
    # Sets that are scored every epoch and written to history.csv, nothing more: they never
    # take part in the selection (a name may not be in select_by as well). "tau" | "taulow" |
    # "hard:babble" ...
    "watch": [],
    # Runs from init_weights: the epoch 0 PESQ-WB these sets must have, e.g.
    # {"validation": 3.297, "newnoise": 3.424}. Further off than expect_tolerance = stop before
    # the first training step (wrong weights, padding, normalisation ...).
    "expect_epoch0": {},
    "expect_tolerance": 0.005,
    # Metric discriminator with a loss of named terms (TF-Locoformer; se/trainers.py
    # MetricTermsTrainer). Before the generator's first step the discriminator alone trains for
    # disc_warmup_batches batches on the start weights' outputs (the generator does not move);
    # then the generator's metric term rises linearly from 0 to its weight over
    # metric_ramp_batches batches. disc_lr: the discriminator's learning rate (0 = lr), constant.
    "disc_warmup_batches": 0,
    "metric_ramp_batches": 0,
    "disc_lr": 0.0,
}

# Training data. The defaults are the course example: every pair whole, as recorded.
SELECT_SPLITS = ("validation", "newnoise", "hard", "lowband")
# record only (train.watch): TAU is scoring material that no training decision may lean on
WATCH_SPLITS = SELECT_SPLITS + ("tau", "taulow")

DATA_DEFAULTS = {
    "segment_seconds": 0.0,          # > 0: a random segment of this length per item
    "remix_prob": 0.0,               # share of items whose noise comes from another train pair
    "remix_snr_db": [-5.0, 20.0],    # SNR range of remixed items (uniform)
    "gain_db": [0.0, 0.0],           # random level change of the pair (uniform)
    "speed_factors": [],             # e.g. [0.9, 0.95, 1.05, 1.1]: playback speeds of the speech
    "speed_prob": 0.0,               # share of remixed items whose speech gets one of them
    "external_noise": "",            # "" | "esc50": noise pool that is not course data
    "external_noise_prob": 0.0,      # share of remixed items whose noise comes from that pool
    "external_speech": "",           # "" | "zeroth": clean speech pool that is not course data
    "external_speech_prob": 0.0,     # share of remixed items whose speech comes from that pool
    # Non-empty: the remixed items follow these recipes instead of external_noise_prob /
    # external_speech_prob / remix_snr_db. Each is {"share": 0.3, "speech": "course" | "zeroth",
    # "noise": "train" | "esc50" | "wham" | "human" | "babble_zeroth" | "train_wide" | "esc50_wide" | "synth_wide",
    # "snr_db": [low, high]}; shares add up to 1, "course" = the item's own clean file, "train" =
    # the noise of another train pair. The *_wide names are the flat, high-band or steady
    # speech-band noises of that source (se/data.py WIDE_LIMITS); synth_wide is made per item.
    "remix_recipes": [],
    "reverb_prob": 0.0,              # share of all items whose speech is reverberated (se/rir.py);
                                     # the target stays the dry speech
    "reverb_rt60": [0.2, 0.6],       # RT60 range in seconds of those room responses (uniform)
}

DEFAULTS = {
    "model": "mask_cnn",
    "model_args": {},
    "loss": "log_mag_l1",
    "discriminator": "",      # "" | "metric" (PESQ-predicting discriminator, se/trainers.py)
    "init_discriminator": "", # start the discriminator from this file ({"state_dict", "source"},
                              # path from the repository root) instead of random weights
    "loss_weights": {},       # other weights for the generator's loss terms in training, e.g.
                              # {"pha": 0.1, "metric": 0.2}; terms not named keep the source's
                              # weights (se/losses.py MPSENET_WEIGHTS and METRIC_WEIGHT, with the
                              # metric discriminator) or the loss's own (TERM_LOSSES, e.g.
                              # "tflocoformer"). The validation loss keeps the default
                              # weights, so it stays comparable between runs.
    "init_weights": "",       # start from this checkpoint (path from the repository root) instead
                              # of random weights; its model and model_args must equal this config's
    "data": DATA_DEFAULTS,
    "train": TRAIN_DEFAULTS,
    "note": "",
}


def _merge(base: dict, new: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if k not in base:
            raise KeyError(f"unknown config key {where}{k!r} (known: {sorted(base)})")
        if isinstance(base[k], dict) and base[k] and isinstance(v, dict):
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate(cfg: dict) -> dict:
    from se.losses import LOSSES
    from se.models import MODELS
    if cfg["model"] not in MODELS:
        raise ValueError(f"unknown model {cfg['model']!r}; registered: {sorted(MODELS)}")
    if cfg["loss"] not in LOSSES:
        raise ValueError(f"unknown loss {cfg['loss']!r}; registered: {sorted(LOSSES)}")
    from se.arch.metric_discriminator import DISCRIMINATORS
    from se.losses import TERM_LOSSES as _TERMS
    if cfg["discriminator"] and (cfg["discriminator"] not in DISCRIMINATORS
                                 or cfg["loss"] not in ("mpsenet", *_TERMS)):
        raise ValueError(f"discriminator must be '' or one of {sorted(DISCRIMINATORS)} and "
                         f"needs the loss 'mpsenet' or one of {sorted(_TERMS)}")
    if cfg["init_discriminator"] and not cfg["discriminator"]:
        raise ValueError("init_discriminator needs a discriminator")
    from se.losses import MPSENET_WEIGHTS, TERM_LOSSES
    lw = cfg["loss_weights"]
    terms = ((*TERM_LOSSES[cfg["loss"]][1], "metric") if cfg["discriminator"]
             and cfg["loss"] in TERM_LOSSES else (*MPSENET_WEIGHTS, "metric") if cfg["discriminator"]
             else tuple(TERM_LOSSES[cfg["loss"]][1]) if cfg["loss"] in TERM_LOSSES else ())
    if not isinstance(lw, dict) or any(k not in terms for k in lw) \
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0
                   for v in lw.values()):
        raise ValueError(f"loss_weights: non-negative numbers for {list(terms)} (it needs the "
                         f"metric discriminator or one of the losses {sorted(TERM_LOSSES)})")
    d = cfg["data"]
    if not 0 <= d["speed_prob"] <= 1 or any(not 0.5 <= f <= 2 for f in d["speed_factors"]) \
            or (d["speed_prob"] > 0 and not (d["speed_factors"] and d["remix_prob"] > 0)):
        raise ValueError("data: speed_prob needs speed_factors within [0.5, 2] and remix_prob > 0")
    from se.data import EXTERNAL_NOISE, WIDE_NOISE
    if d["external_noise"] not in ("", *EXTERNAL_NOISE) or not 0 <= d["external_noise_prob"] <= 1 \
            or (d["external_noise_prob"] > 0 and not (d["external_noise"] and d["remix_prob"] > 0)):
        raise ValueError(f"data: external_noise is '' or one of {sorted(EXTERNAL_NOISE)}; "
                         "external_noise_prob needs it and remix_prob > 0")
    from se.data import EXTERNAL_SPEECH
    if d["external_speech"] not in ("", *EXTERNAL_SPEECH) or not 0 <= d["external_speech_prob"] <= 1             or (d["external_speech_prob"] > 0 and not (d["external_speech"] and d["remix_prob"] > 0)):
        raise ValueError(f"data: external_speech is '' or one of {sorted(EXTERNAL_SPEECH)}; "
                         "external_speech_prob needs it and remix_prob > 0")
    recipes = d["remix_recipes"]
    if not isinstance(recipes, list) or any(
            not isinstance(r, dict) or set(r) != {"share", "speech", "noise", "snr_db"}
            or isinstance(r["share"], bool) or not isinstance(r["share"], (int, float))
            or not r["share"] > 0 or r["speech"] not in ("course", *EXTERNAL_SPEECH)
            or r["noise"] not in ("train", *EXTERNAL_NOISE, *WIDE_NOISE)
            or not isinstance(r["snr_db"], list)
            or len(r["snr_db"]) != 2 or r["snr_db"][0] > r["snr_db"][1] for r in recipes) \
            or (recipes and (abs(sum(r["share"] for r in recipes) - 1) > 1e-6
                             or d["remix_prob"] <= 0 or d["external_noise"] or d["external_speech"]
                             or d["external_noise_prob"] > 0 or d["external_speech_prob"] > 0)):
        raise ValueError(
            "data: remix_recipes is a list of {share > 0, speech: 'course' or one of "
            f"{sorted(EXTERNAL_SPEECH)}, noise: 'train' or one of "
            f"{sorted((*EXTERNAL_NOISE, *WIDE_NOISE))}, snr_db: "
            "[low, high]} whose shares add up to 1; it needs remix_prob > 0 and replaces "
            "external_noise / external_speech (leave those empty)")
    if not 0 <= d["reverb_prob"] <= 1 or len(d["reverb_rt60"]) != 2             or not 0.05 <= d["reverb_rt60"][0] <= d["reverb_rt60"][1] <= 2:
        raise ValueError("data: 0 <= reverb_prob <= 1 and reverb_rt60 is [low, high] within "
                         "[0.05, 2] seconds")
    if d["segment_seconds"] < 0 or not 0 <= d["remix_prob"] <= 1 or \
            d["remix_snr_db"][0] > d["remix_snr_db"][1] or d["gain_db"][0] > d["gain_db"][1]:
        raise ValueError("data: segment_seconds >= 0, 0 <= remix_prob <= 1, ranges are [low, high]")
    t = cfg["train"]
    if t["optimizer"] not in ("adam", "adamw") \
            or t["scheduler"] not in ("plateau", "exponential", "cosine") \
            or not 0 < t["lr_gamma"] <= 1 or t["val_batch_size"] < 0:
        raise ValueError("train: optimizer adam|adamw, scheduler plateau|exponential|cosine, "
                         "0 < lr_gamma <= 1, val_batch_size >= 0")
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool)  # noqa: E731
    if not whole(t["warmup_steps"]) or t["warmup_steps"] < 0 or not whole(t["accum_steps"]) \
            or t["accum_steps"] < 1 or isinstance(t["grad_clip"], bool) or t["grad_clip"] < 0 \
            or (t["warmup_steps"] > 0 and t["scheduler"] != "cosine") \
            or not isinstance(t["grad_checkpoint"], bool) or not isinstance(t["freeze"], list) \
            or any(not isinstance(f, str) or not f for f in t["freeze"]):
        raise ValueError("train: warmup_steps >= 0 (cosine only), accum_steps >= 1, grad_clip >= 0, "
                         "grad_checkpoint true|false, freeze = list of parameter name prefixes")
    if cfg["discriminator"] and cfg["loss"] == "mpsenet" and (
            t["scheduler"] == "cosine" or t["accum_steps"] > 1 or t["grad_clip"] > 0):
        raise ValueError("train: cosine, accum_steps and grad_clip are not built into the "
                         "MP-SENet metric-discriminator trainer")
    staged = cfg["discriminator"] and cfg["loss"] in TERM_LOSSES
    if not whole(t["disc_warmup_batches"]) or t["disc_warmup_batches"] < 0 \
            or not whole(t["metric_ramp_batches"]) or t["metric_ramp_batches"] < 0 \
            or isinstance(t["disc_lr"], bool) or t["disc_lr"] < 0 \
            or ((t["disc_warmup_batches"] or t["metric_ramp_batches"] or t["disc_lr"]) and not staged):
        raise ValueError("train: disc_warmup_batches >= 0, metric_ramp_batches >= 0, disc_lr >= 0; "
                         f"they need a discriminator with one of the losses {sorted(TERM_LOSSES)}")
    sets = t["select_by"]
    if not isinstance(sets, list) or not sets or len(set(sets)) != len(sets) or any(
            not isinstance(s, str) or s.split(":")[0] not in SELECT_SPLITS or s.count(":") > 1
            or s.endswith(":") for s in sets) or not 0 <= t["ema_decay"] < 1:
        raise ValueError(f"train: select_by is a list of {SELECT_SPLITS} or split:subset without "
                         "repeats, 0 <= ema_decay < 1")
    watch = t["watch"]
    if not isinstance(watch, list) or len(set(watch)) != len(watch) or set(watch) & set(sets) \
            or any(not isinstance(s, str) or s.split(":")[0] not in WATCH_SPLITS
                   or s.count(":") > 1 or s.endswith(":") for s in watch):
        raise ValueError(f"train: watch is a list of {WATCH_SPLITS} or split:subset without "
                         "repeats, and none of them may be in select_by (record only)")
    expect = t["expect_epoch0"]
    known = {"validation", "newnoise", *sets, *watch}
    if not isinstance(expect, dict) or (expect and not cfg["init_weights"]) \
            or any(k not in known or isinstance(v, bool) or not isinstance(v, (int, float))
                   for k, v in expect.items()) \
            or isinstance(t["expect_tolerance"], bool) or not t["expect_tolerance"] > 0:
        raise ValueError(f"train: expect_epoch0 maps some of {sorted(known)} to their epoch 0 "
                         "PESQ-WB (needs init_weights), expect_tolerance > 0")
    if t["batch_size"] <= 0 or not 0 < t["min_lr"] <= t["lr"]:
        raise ValueError("batch_size > 0 and 0 < min_lr <= lr are required")
    if not 1 <= t["min_epochs"] <= t["max_epochs"] or t["patience"] <= 0:
        raise ValueError("1 <= min_epochs <= max_epochs and patience > 0 are required")
    if not 0 < t["lr_factor"] < 1:
        raise ValueError("0 < lr_factor < 1 is required")
    MODELS[cfg["model"]](**cfg["model_args"])   # fails early on bad model settings
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        cfg = _merge(DEFAULTS, json.loads(Path(path).read_text(encoding="utf-8")))
    cfg = apply_overrides(cfg, overrides or [])
    return validate(cfg)


def complete(cfg: dict) -> dict:
    """A stored config (run folder, checkpoint) with settings added since it was written."""
    return validate(_merge(DEFAULTS, cfg))


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """['train.lr=5e-4', 'model_args.hidden_channels=[128,128]'] -> cfg (values are JSON)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"--set needs key=value, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        known = {"train": TRAIN_DEFAULTS, "data": DATA_DEFAULTS}.get(parents[0] if parents else "")
        if known is not None and last not in known:
            raise KeyError(f"unknown {parents[0]} setting {last!r}")
        node[last] = value
    return cfg
