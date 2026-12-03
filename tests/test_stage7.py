"""Stage 7: band-wise ensemble weights, the M slot verdict, out-of-fold weight search, and the
scoring path against the submission path."""
import numpy as np
import pytest
import torch

from conftest import SMALL
from se.bands import BANDS, band_masks, bin_weights
from se.checkpoint import load_model, save_checkpoint
from se.inference import enhance
from se.models import build_model
from tools import mix_study as ms
from tools import stage7
from tools.make_ensemble import combine


# -- bands ---------------------------------------------------------------------------------------

def test_three_bands_add_up_to_one_and_cross_over_smoothly():
    masks = band_masks()
    assert masks.shape == (3, 201) and torch.allclose(masks.sum(0), torch.ones(201, dtype=torch.float64))
    hz = lambda f: round(f / 40)                                    # noqa: E731 - bin of a frequency
    assert masks[:, hz(120)].tolist() == [1, 0, 0] and masks[:, hz(1000)].tolist() == [0, 1, 0]
    assert masks[:, hz(5000)].tolist() == [0, 0, 1]
    assert abs(float(masks[0, hz(300)]) - 0.5) < 0.2 and abs(float(masks[2, hz(3400)]) - 0.5) < 1e-9
    assert float((masks >= 0).all()) and float(masks[:, 1:].sub(masks[:, :-1]).abs().max()) <= 0.75
    inside = (masks > 0).sum(0)
    assert int(inside.max()) == 2                                   # never three bands in one bin


def test_bin_weights_follow_the_bands_and_add_up_to_one():
    w = bin_weights([[1, 0, 0], [0.5, 0.2, 0.3], [0, 0, 2]])
    assert w.shape == (3, 201) and torch.allclose(w.sum(0), torch.ones(201, dtype=torch.float64))
    assert w[:, 2].tolist() == [1, 0, 0] and w[:, 190].tolist() == [0, 0, 1]
    assert torch.allclose(w[:, 50], torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64))
    same = bin_weights([[5, 2, 3]] * 3)
    assert torch.allclose(same, torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64)[:, None].expand(3, 201))
    for bad in ([[1, 0, 0]] * 2, [[1, 0, 0], [0, 0, 0], [0, 0, 1]], [[1, -1, 1]] * 3):
        with pytest.raises(ValueError):
            bin_weights(bad)


def tiny_members(tmp_path, n=3):
    paths = []
    for i in range(n):
        torch.manual_seed(i)
        path = tmp_path / f"m{i}.pt"
        save_checkpoint(path, build_model("mask_cnn", SMALL), "mask_cnn", SMALL, {"seed": i})
        paths.append(path)
    return paths


def noisy_files(n=5, t=16000, seed=0):
    rng = np.random.default_rng(seed)
    tone = np.sin(np.arange(t) * 0.05) * (np.sin(np.arange(t) / 900.0) > 0)
    return np.stack([0.2 * tone * rng.uniform(0.5, 1.5) + 0.05 * rng.standard_normal(t) for _ in range(n)])


def test_band_weights_in_the_ensemble(tmp_path):
    paths = tiny_members(tmp_path)
    x = torch.from_numpy(noisy_files(2)).float()
    plain, _, _ = combine(paths, [0.5, 0.2, 0.3], None, "mag", 0, 0.5)
    same, args, meta = combine(paths, [0.5, 0.2, 0.3], None, "mag", 0, 0.5, [[0.5, 0.2, 0.3]] * 3)
    other, _, _ = combine(paths, [0.5, 0.2, 0.3], None, "mag", 0, 0.5,
                          [[0.5, 0.2, 0.3], [0.3, 0.3, 0.4], [0.7, 0.1, 0.2]])
    with torch.no_grad():
        a, b, c = plain.enhance(x), same.enhance(x), other.enhance(x)
    assert torch.allclose(a, b, atol=1e-6) and not torch.allclose(a, c, atol=1e-4)
    assert args["band_weights"] == [[0.5, 0.2, 0.3]] * 3 and "band weights" in meta["source"]
    assert "bin_weights" not in same.state_dict()                   # derived, not stored
    out = tmp_path / "e.pt"
    save_checkpoint(out, other, "ensemble", {**args, "band_weights": other.band_weights}, meta)
    again, _ = load_model(out)
    with torch.no_grad():
        assert torch.equal(again.enhance(x), c)
    for bad in ({"combine": "wave"}, {"combine": "mag", "band_weights": [[1, 1]] * 3}):
        with pytest.raises(ValueError):
            build_model("ensemble", {"members": args["members"], "band_weights": [[1, 1, 1]] * 3, **bad})


# -- scoring path = submission path ------------------------------------------------------------

@pytest.mark.parametrize("bands", [None, {"low": {"A": 0.7, "B": 0.1, "C": 0.2},
                                          "mid": {"A": 0.5, "B": 0.2, "C": 0.3},
                                          "high": {"A": 0.3, "B": 0.4, "C": 0.3}}])
def test_scoring_path_gives_the_file_the_submission_path_writes(tmp_path, bands):
    """Five files through se.inference.enhance of the built ensemble (what denoise.py calls) and
    through tools/stage7.mix on the members' saved outputs: same 16-bit samples, same PESQ.
    Covers the STFT window and hop, the band synthesis, the phase member and the place of PCS."""
    paths = tiny_members(tmp_path)
    names = ("A", "B", "C")
    weights = dict(zip(names, (0.5, 0.2, 0.3)))
    rows = [[bands[b][m] for m in names] for b in BANDS] if bands else None
    model, args, meta = combine(paths, [0.5, 0.2, 0.3], None, "mag", 0, 0.5, rows)
    out = tmp_path / "e.pt"
    save_checkpoint(out, model, "ensemble", args, meta)
    model, _ = load_model(out)
    noisy = noisy_files(5)
    device = torch.device("cpu")
    saved = {}
    for name, path in zip(names, paths):                             # as mix_study.py dump keeps them
        member, _ = load_model(path)
        saved[name] = torch.from_numpy(np.stack(
            [enhance(member, x, 16000, device) for x in noisy]).astype(np.float32).astype(np.float64))
    scored = stage7.mix(saved, None if bands else weights, "A", 0.5, bands)
    without_pcs = stage7.mix(saved, None if bands else weights, "A", 0.0, bands)
    assert np.abs(scored - without_pcs).max() > 1e-3                 # PCS is in the path
    for i, x in enumerate(noisy):
        r = stage7.compare_paths(enhance(model, x, 16000, device), scored[i], x)
        assert r["max_steps"] <= 1
        if np.isfinite(r["pesq_submitted"]):
            assert abs(r["pesq_submitted"] - r["pesq_scored"]) < 1e-3
    worse = stage7.compare_paths(enhance(model, noisy[0], 16000, device), without_pcs[0], noisy[0])
    assert worse["max_steps"] > 2                                    # the check can fail


def test_level_correction_is_the_same_number_in_both_paths():
    """level="proj" inside the TF-Locoformer wrapper against mix_study's gain on a saved output."""
    from se.arch.tflocoformer import LocoDenoiser
    model = LocoDenoiser(level="proj")
    rng = np.random.default_rng(0)
    noisy = 0.1 * rng.standard_normal((4, 8000))
    raw = noisy / np.array([1.2, 1.5, 2.5, 1.0])[:, None] + 0.01 * rng.standard_normal((4, 8000))
    raw[3] = 0.0                                                     # silent output -> the constant
    model._enhance_any_length = lambda mixture: torch.from_numpy(raw).float()
    inside = model.enhance(torch.from_numpy(noisy).float()).double().numpy()
    outside = ms.apply_gain("Z:" + stage7.LEVEL, "Z", noisy.astype(np.float32).astype(np.float64),
                            raw.astype(np.float32).astype(np.float64))
    gains = [ms.proj_gain(x.astype(np.float32).astype(np.float64), y.astype(np.float32).astype(np.float64),
                          1.484, 1.35, 1.65) for x, y in zip(noisy, raw)]
    assert abs(gains[0] - 1.35) < 1e-9 and 1.35 < gains[1] < 1.65 and abs(gains[2] - 1.65) < 1e-9
    assert gains[3] == 1.484
    assert np.abs(inside - outside).max() < 1e-6
    assert np.array_equal(ms.apply_gain("Z:" + stage7.LEVEL, "F", noisy, raw), raw)   # only L


# -- M slot verdict ------------------------------------------------------------------------------

def diff(**sets):
    quiet = (0.0, -0.01, 0.01, 80, 80)
    return {**{s: quiet for s in (*stage7.GUARD, stage7.GAIN)},
            **{k.replace("_", ":"): (*v, 0, 0) for k, v in sets.items()}}


def test_m_is_replaced_only_without_loss_and_with_a_real_babble_gain():
    gain = (0.04, 0.02, 0.06)
    winner, why = stage7.m_verdict({"B": diff(hard_babble=gain)}, "R")
    assert winner == "B" and why["B"].startswith("passes")
    for lost in ("validation", "tau", "taulow", "hard_reverb"):      # one set clearly lower
        winner, why = stage7.m_verdict({"B": diff(hard_babble=gain, **{lost: (-0.03, -0.05, -0.01)})}, "R")
        assert winner == "R" and "loses on " + lost.replace("_", ":") in why["B"]
    # lower on average but the interval reaches 0: not a loss
    assert stage7.m_verdict({"B": diff(hard_babble=gain, tau=(-0.01, -0.03, 0.01))}, "R")[0] == "B"
    # a babble gain whose interval reaches 0 is not a gain
    winner, why = stage7.m_verdict({"B": diff(hard_babble=(0.02, -0.01, 0.05))}, "R")
    assert winner == "R" and "no real gain" in why["B"]
    winner, _ = stage7.m_verdict({"B": diff(hard_babble=gain), "C": diff(hard_babble=(0.07, 0.03, 0.1)),
                                  "W": diff(hard_babble=(0.2, 0.1, 0.3), tau=(-0.1, -0.2, -0.05))}, "R")
    assert winner == "C"
    assert stage7.m_verdict({}, "R")[0] == "R"


# -- weights -------------------------------------------------------------------------------------

def test_out_of_fold_scores_come_from_weights_picked_without_that_speaker():
    groups = {"a": np.array(["s1"] * 4 + ["s2"] * 4 + ["s3"] * 4), "b": np.array(["s1", "s2", "s3"] * 2)}
    flat = {s: np.full(len(g), 3.0) for s, g in groups.items()}
    better = {s: v + 0.1 for s, v in flat.items()}
    # "lucky" is best on speaker s1's own files only: picking it needs s1 in the training folds
    lucky = {s: np.where(g == "s1", 4.0, 2.9) for s, g in groups.items()}
    scores = {"base": flat, "better": better, "lucky": lucky}
    held, picked = stage7.out_of_fold(scores, groups, list(scores))
    assert picked == {"s1": "better", "s2": "lucky", "s3": "lucky"}
    assert held["a"].tolist() == [3.1] * 4 + [2.9] * 8 and not np.isnan(held["b"]).any()
    mean, lo, hi, *_ = stage7.against(held, scores, "base")
    assert mean < 0                                                  # the lucky pick does not hold up
    held, picked = stage7.out_of_fold(scores, groups, ["base", "better"])
    assert set(picked.values()) == {"better"} and stage7.against(held, scores, "base")[1] > 0
    assert abs(stage7.objective(scores, "lucky") - np.mean([lucky["a"].mean(), lucky["b"].mean()])) < 1e-12


def test_band_settings_are_the_centre_and_one_tilt_per_band():
    centre = {"Z": 0.5, "F": 0.2, "R": 0.3}
    assert stage7.tilted(centre, "R") == {"Z": 0.4, "F": 0.1, "R": 0.5}
    edge = stage7.tilted({"Z": 0.9, "F": 0.0, "R": 0.1}, "Z")        # nothing below 0, sum 1
    assert edge["F"] == 0 and abs(sum(edge.values()) - 1) < 1e-3 and min(edge.values()) >= 0
    settings = stage7.band_settings(centre)
    assert len(settings) == 4 ** 3 and stage7.key_of(centre) in settings
    assert sum(k.startswith("global") for k in settings) == 4       # the same weights in all bands
    assert stage7.key_of(None, {b: centre for b in BANDS}) == stage7.key_of(centre)
    assert all(abs(sum(row.values()) - 1) < 1e-3 for _, bands in settings.values() for row in bands.values())


def test_the_objective_never_sees_esc50_and_folds_are_by_speaker(monkeypatch):
    assert set(stage7.OBJECTIVE) == {"validation", "tau", "taulow"}
    assert not set(stage7.OBJECTIVE) & {"newnoise", "hard", "lowband"}
    assert set(stage7.MONITOR) | set(stage7.OBJECTIVE) == set(stage7.SPLITS)
    rows = [{"segment_id": f"speaker{15 + i % 5:03d}_utt01_seg{i:04d}_tau"} for i in range(10)]
    monkeypatch.setattr(stage7, "read_manifest", lambda split: rows)
    assert stage7.speakers_of("tau").tolist() == [f"speaker{15 + i % 5:03d}" for i in range(10)]
    monkeypatch.setattr(stage7, "read_manifest", lambda split: [{"segment_id": "x1"}])
    with pytest.raises(ValueError):
        stage7.speakers_of("tau")
