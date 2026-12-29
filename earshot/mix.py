"""Can one thing be heard while another plays? Compares both in the bands of the ear, moment by moment."""
import numpy as np
from scipy.signal import stft

EDGES = np.array([100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700])  # Bark
# how much each band matters for understanding speech, roughly after ANSI S3.5
SPEECH = np.array([.010, .026, .041, .057, .057, .057, .057, .057, .057, .057, .057, .057, .057, .057, .057, .057, .046, .034, .023, .011])


def heard(front, back, front_db=0., back_db=0., sr=22050):
    """Share of `front` that stands clear of `back`, 0 to 1. Below about 0.45 speech gets hard to follow."""
    a, b = front.at(sr) * 10 ** (front_db / 20), back.at(sr) * 10 ** (back_db / 20)
    if len(b) < len(a): b = np.tile(b, int(np.ceil(len(a) / max(1, len(b)))))
    f, _, A = stft(a, sr, nperseg=1024); P = lambda Z: np.array([(np.abs(Z[(f >= p) & (f < q)]) ** 2).sum(axis=0) for p, q in zip(EDGES, EDGES[1:])]) + 1e-14
    A = P(A); live = A.sum(axis=0) > A.sum(axis=0).max() * 1e-3; starts = range(0, max(1, len(b) - len(a) + 1), max(1, int(sr * 2))); out = []
    for i in list(starts)[:60]:
        B = P(stft(b[i: i + len(a)], sr, nperseg=1024)[2]); snr = np.clip((10 * np.log10(A / B)[:, live] + 15) / 30, 0, 1); out.append(float((SPEECH / SPEECH.sum()) @ snr.mean(axis=1)))
    return {"middle": round(float(np.median(out)), 2), "worst": round(min(out), 2)}
