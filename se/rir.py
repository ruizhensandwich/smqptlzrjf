"""Room impulse responses for training-time reverberation (se/data.py RemixedSpeech).

Image-source method for a rectangular room (Allen & Berkley 1979), written here from the
textbook formulas; no outside code or recordings. It is a different generator from the one
behind the "reverb" subset of the hard evaluation set (tools/make_hardset.py: a unit direct
sound followed by exponentially decaying white noise), so the evaluation responses are never
seen in training.

Every response is cut so that the direct sound is sample 0 with value 1: speech convolved with
it contains the dry speech unchanged and undelayed, and the dry speech is the training target.
"""
import numpy as np

SOUND_SPEED = 343.0
POOL_SIZE = 512
POOL_SEED = 20261129


def shoebox_response(rt60: float, rng: np.random.Generator, rate: int = 16000) -> np.ndarray:
    """One response of a random rectangular room whose Eyring reverberation time is rt60.

    Room 3-8 m x 3-8 m x 2.4-4 m, source and microphone at least 0.5 m from every wall and
    0.3-1.0 m apart, one absorption coefficient for all six walls. Reflections are placed at the
    nearest sample; the response is rt60 seconds long from the direct sound on.

    A rectangular room with equal walls decays more slowly than Eyring's formula says (the
    field is not diffuse), about 1.5 times here. So the measured decay (decay_time) is brought
    to rt60 with an exponential window; the direct sound is not touched.
    """
    while True:
        size = rng.uniform([3.0, 3.0, 2.4], [8.0, 8.0, 4.0])
        src = rng.uniform(0.5, size - 0.5)
        mic = rng.uniform(0.5, size - 0.5)
        direct = float(np.linalg.norm(src - mic))
        if 0.3 <= direct <= 1.0:
            break
    volume = float(np.prod(size))
    surface = 2 * float(size[0] * size[1] + size[1] * size[2] + size[0] * size[2])
    absorption = min(0.99, 1 - np.exp(-0.161 * volume / (surface * rt60)))      # Eyring
    beta = np.sqrt(1 - absorption)                                             # wall reflection
    reach = direct + SOUND_SPEED * rt60 * 1.0001                                        # longest path kept
    axes = []
    for a in range(3):          # per axis: image coordinate offsets and their wall-hit counts
        n = np.arange(-int(np.ceil(reach / (2 * size[a]))) - 1,
                      int(np.ceil(reach / (2 * size[a]))) + 2)
        pos = np.concatenate([src[a] + 2 * n * size[a], -src[a] + 2 * n * size[a]]) - mic[a]
        hits = np.concatenate([np.abs(2 * n), np.abs(2 * n - 1)])
        keep = np.abs(pos) <= reach
        axes.append((pos[keep], hits[keep]))
    (x, hx), (y, hy), (z, hz) = axes
    d = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
    hits = hx[:, None, None] + hy[None, :, None] + hz[None, None, :]
    keep = d <= reach
    d, hits = d[keep], hits[keep]
    start = int(round(direct / SOUND_SPEED * rate))
    index = np.rint(d / SOUND_SPEED * rate).astype(np.int64) - start
    h = np.bincount(index, weights=beta ** hits * (direct / d), minlength=int(rt60 * rate) + 1)
    h = h[:int(rt60 * rate)]
    for _ in range(3):  # exp(-6.908 t / T) is -60 dB at T: change the rate from measured to rt60
        measured = decay_time(h, rate)
        if measured > 0:
            h = h * np.exp(-6.908 * (1 / rt60 - 1 / measured) * np.arange(h.size) / rate)
    h[0] = 1.0          # the direct sound alone (a reflection landing on the same sample is dropped)
    return h


def response_pool(rt60_range, size: int = POOL_SIZE, seed: int = POOL_SEED) -> list[np.ndarray]:
    """The same `size` responses on every machine: RT60 uniform in rt60_range."""
    rng = np.random.default_rng(seed)
    return [shoebox_response(float(rng.uniform(*rt60_range)), rng).astype(np.float32)
            for _ in range(size)]


def decay_time(h: np.ndarray, rate: int = 16000) -> float:
    """RT60 from the backward-integrated energy (line through -5 and -25 dB, times 3)."""
    energy = np.cumsum(h[::-1].astype(np.float64) ** 2)[::-1]
    db = 10 * np.log10(energy / energy[0] + 1e-30)
    a, b = int(np.argmax(db <= -5)), int(np.argmax(db <= -25))
    return 3.0 * (b - a) / rate
