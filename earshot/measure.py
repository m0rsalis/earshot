"""What can be measured in a sound. Every number here has a test with a signal whose answer is known."""
import numpy as np
from scipy.signal import lfilter, resample_poly, stft, find_peaks

BANDS = {"sub": (20, 60), "bass": (60, 200), "lowmid": (200, 600), "mid": (600, 2000), "presence": (2000, 6000), "air": (6000, 16000)}
KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])  # Krumhansl and Kessler
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
db = lambda v, floor=1e-10: 10 * np.log10(np.maximum(v, floor))


def _weight(x, sr):
    """The K weighting of ITU-R BS.1770, computed for any sample rate."""
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K, V = np.tan(np.pi * f0 / sr), 10 ** (G / 20); Vb = V ** 0.4996667741545416; a0 = 1 + K / Q + K * K
    x = lfilter([(V + Vb * K / Q + K * K) / a0, 2 * (K * K - V) / a0, (V - Vb * K / Q + K * K) / a0], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], x, axis=0)
    f0, Q = 38.13547087602444, 0.5003270373238773; K = np.tan(np.pi * f0 / sr); a0 = 1 + K / Q + K * K
    return lfilter([1, -2, 1], [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0], x, axis=0)


def _blocks(p, sr, size, hop):
    n, h = int(size * sr), max(1, int(hop * sr)); c = np.concatenate([[0], np.cumsum(p)])
    if len(p) < n: return np.array([c[-1] / max(1, len(p))])
    i = np.arange(0, len(p) - n + 1, h); return (c[i + n] - c[i]) / n


def loudness(s):
    """Integrated loudness in LUFS, loudness range in LU, and the short-term curve (3 s, ten a second)."""
    p = (_weight(s.x, s.sr) ** 2).sum(axis=1); L = lambda v: -0.691 + db(v)
    b = _blocks(p, s.sr, .4, .1); g = b[L(b) > -70]
    if not len(g): return -np.inf, 0.0, L(b)
    g2 = g[L(g) > L(g.mean()) - 10]; st = _blocks(p, s.sr, 3, .1); r = st[L(st) > -70]; lra = 0.0
    if len(r) > 10: r = L(r[L(r) > L(r.mean()) - 20]); lra = float(np.percentile(r, 95) - np.percentile(r, 10))
    return float(L(g2.mean())), lra, L(st)


def peaks(s):
    """Highest sample and highest point between samples in dBFS, and how many samples sit in runs at the ceiling."""
    a = np.abs(s.x); top = a.max(initial=0); up = max(np.abs(resample_poly(s.x[:, c], 4, 1)).max(initial=0) for c in range(s.x.shape[1])) if len(s.x) else 0
    flat = 0
    if top > .2:
        for c in range(a.shape[1]):
            hot = np.concatenate([[0], (a[:, c] > top * .9995).astype(int), [0]]); d = np.diff(hot); n = np.where(d < 0)[0] - np.where(d > 0)[0]; flat += int(n[n >= 4].sum())
    return float(2 * db(top)), float(2 * db(up)), flat


def clicks(s):
    """Moments where the wave jumps in a way its surroundings do not explain: cracks, bad cuts, missing buffers."""
    out = []
    for c in range(s.x.shape[1]):
        d = np.abs(np.diff(s.x[:, c], n=2)); n = 256
        if len(d) < 4 * n: continue
        m = len(d) // n; q = d[: m * n].reshape(m, n); top = q.max(axis=1); mid = np.median(q, axis=1) + 1e-6; near = np.array([np.median(top[max(0, i - 8): i + 9]) for i in range(m)])
        # one sample stands out inside its own block, and the block stands out among its neighbours; a drum has many such blocks and a ringing tail
        rest = np.sort(q, axis=1)[:, -12]
        for i in np.where((top > .02) & (top > 10 * mid) & (top > 6 * near) & (top > 5 * rest))[0]:
            at = i * n + int(q[i].argmax()); k = int(.004 * s.sr); far = int(.03 * s.sr); before, after = d[max(0, at - far): max(1, at - k)], d[at + k: at + far]
            # a stroke on something rings on afterwards, a crack leaves everything as it was
            if len(after) and len(before) and np.sqrt((after ** 2).mean()) > 1.6 * np.sqrt((before ** 2).mean()) + 1e-5: continue
            out.append(float(at / s.sr))
    out.sort(); r = []
    for t in out:
        if not r or t - r[-1] > .005: r.append(t)
    return r


def spectrum(s, size=4096):
    f, t, Z = stft(s.mono, s.sr, nperseg=min(size, max(256, len(s.x))), noverlap=None, boundary=None, padded=False); return f, t, np.abs(Z) ** 2


def tone(s):
    f, _, P = spectrum(s); m = P.mean(axis=1); tot = m[(f >= 20)].sum() + 1e-20; w = f >= 20; c = np.cumsum(m[w]) / tot
    bands = {k: float(db(m[(f >= a) & (f < b)].sum() / tot, 1e-9)) for k, (a, b) in BANDS.items()}
    # the edge above which there is nothing: a low bit rate or a source of low quality. Compared with the band just below it
    v = db(m, 1e-16); top = np.median(v[(f > 1000) & (f < 5000)]) if (f > 5000).any() else v.max(); alive = f[(v > top - 65)]; edge = float(alive.max()) if len(alive) else 0.
    g = np.exp(np.mean(np.log(m[w] + 1e-20))) / (m[w].mean() + 1e-20)
    return {"bands": bands, "centroid": float((f[w] * m[w]).sum() / tot), "rolloff": float(f[w][min(len(c) - 1, np.searchsorted(c, .85))]), "edge": edge, "flatness": float(g)}


def hum(s):
    """How far mains hum stands above its surroundings, dB, at 50 and 60 Hz. Music may play those notes, so it has to be there all the time."""
    if s.seconds < 2: return {50: 0., 60: 0.}
    n = int(s.sr * 1.0); m = len(s.x) // n; r = {}; X = np.abs(np.fft.rfft(s.mono[: m * n].reshape(m, n) * np.hanning(n), axis=1)) ** 2
    for h in (50, 60):
        v = []
        for k in (h, 2 * h, 3 * h): near = np.r_[X[:, k - 7: k - 2].T, X[:, k + 3: k + 8].T]; v.append(np.percentile(db(X[:, k]) - db(np.median(near, axis=0)), 10))
        r[h] = float(np.sort(v)[1])  # two of the three harmonics
    return r


def flux(s, sr=22050, hop=256):
    """How much new sound begins at every moment."""
    x = s.at(sr); n = 1024
    if len(x) < n * 2: return np.zeros(2), sr / hop
    _, _, Z = stft(x, sr, nperseg=n, noverlap=n - hop, boundary=None, padded=False); L = np.log1p(200 * np.abs(Z)); d = np.maximum(0, np.diff(L, axis=1)).sum(axis=0); k = 43; pad = np.pad(d, k // 2, mode="edge"); base = np.convolve(pad, np.ones(k) / k, "valid"); return np.maximum(0, d - base), sr / hop


def rhythm(s):
    """Tempo in beats a minute, how firmly it is held (0 to 1), and new sounds a second."""
    o, fr = flux(s)
    if o.max(initial=0) <= 0: return {"tempo": 0., "hold": 0., "onsets": 0.}
    pk, _ = find_peaks(o, height=max(o.max() * .12, np.percentile(o, 75)), distance=int(fr * .07)); on = len(pk) / s.seconds
    if s.seconds < 5: return {"tempo": 0., "hold": 0., "onsets": float(on)}
    q = o - o.mean(); n = 2 ** int(np.ceil(np.log2(2 * len(q)))); F = np.fft.rfft(q, n); ac = np.fft.irfft(np.abs(F) ** 2)[: len(q)]; ac /= ac[0] + 1e-12; ac *= len(q) / np.maximum(len(q) - np.arange(len(q)), len(q) * .3)
    bpm = np.arange(50, 201, .25); lag = 60 * fr / bpm; ok = lag * 4 < len(ac) - 2; at = lambda l: np.interp(l, np.arange(len(ac)), ac)
    v = np.where(ok, (at(lag) + .6 * at(2 * lag) + .4 * at(4 * lag)) / 2, -1) * np.exp(-.5 * (np.log2(bpm / 118) / .9) ** 2); i = int(v.argmax()); return {"tempo": float(bpm[i]), "hold": float(np.clip(at(lag[i]), 0, 1)), "onsets": float(on)}


def chroma(s, sr=11025):
    x = s.at(sr); n = 4096
    if len(x) < n: return np.zeros((12, 1))
    f, _, Z = stft(x, sr, nperseg=n, noverlap=n * 7 // 8, boundary=None, padded=False); P = np.abs(Z); C = np.zeros((12, P.shape[1])); w = (f > 60) & (f < 2200); k = np.round(12 * np.log2(f[w] / 440)).astype(int) + 9
    for i in range(12): C[i] = P[w][k % 12 == i].sum(axis=0)
    return C / (C.max(axis=0) + 1e-9)


def key(s):
    c = chroma(s).mean(axis=1)
    if c.std() < 1e-6: return "", 0.
    r = [(np.corrcoef(np.roll(p, i), c)[0, 1], KEYS[i] + n) for i in range(12) for p, n in ((MAJOR, " major"), (MINOR, " minor"))]; r.sort(reverse=True); return r[0][1], float(r[0][0] - r[2][0])


def arc(s, parts=16):
    """Loudness of each sixteenth of the piece against its loudest: where it builds and where it rests."""
    p = (_weight(s.x, s.sr) ** 2).sum(axis=1); v = np.array([q.mean() if len(q) else 0 for q in np.array_split(p, parts)]); return [float(q) for q in db(v / (v.max() + 1e-20), 1e-6)]


def repeats(s):
    """How much of a piece says something it has said before: the share of its seconds with a near twin at least eight seconds away, by harmony."""
    if s.seconds < 24: return 0.
    C = chroma(s); m = C.shape[1] / s.seconds; half = max(1, round(m)); hop = max(1, round(m / 2))
    F = np.array([np.r_[C[:, i: i + half].mean(axis=1), C[:, i + half: i + 2 * half].mean(axis=1)] for i in range(0, C.shape[1] - 2 * half, hop)])
    F -= F.mean(axis=0); F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9; S = F @ F.T; i = np.arange(len(F)); S[np.abs(i[:, None] - i[None]) < 8 * m / hop] = -1
    return float((S.max(axis=1) > .86).mean())


def seam(s):
    """What one hears when the sound starts again right after its end: a jump in the wave (against its usual steps), a step in loudness (dB) and in colour (0 to 1)."""
    x = s.mono; n = min(len(x) // 4, int(.12 * s.sr))
    if n < 64: return {"jump": 0., "level": 0., "colour": 0.}
    step = np.percentile(np.abs(np.diff(x)), 99) + 1e-6; a, b = x[-n:], x[:n]; w = np.hanning(n); A, B = (np.abs(np.fft.rfft(v * w)) ** 2 for v in (a, b)); f = np.fft.rfftfreq(n, 1 / s.sr); e = np.geomspace(60, min(12000, s.sr / 2), 13); g = lambda P: np.array([P[(f >= p) & (f < q)].sum() for p, q in zip(e, e[1:])]) + 1e-12; p, q = g(A), g(B)
    return {"jump": float(abs(x[0] - x[-1]) / step), "level": float(db((b ** 2).mean() + 1e-12, 1e-12) - db((a ** 2).mean() + 1e-12, 1e-12)), "colour": float(.5 * np.abs(p / p.sum() - q / q.sum()).sum())}


def quiet(s, below=-60):
    """Silence before the first and after the last sound, seconds."""
    a = np.abs(s.x).max(axis=1) > 10 ** (below / 20); i = np.where(a)[0]; return (s.seconds, 0.) if not len(i) else (float(i[0] / s.sr), float((len(a) - 1 - i[-1]) / s.sr))


def stereo(s):
    """Width from 0 (one point) to 1, and what is lost when both channels go to one loudspeaker, dB."""
    if s.x.shape[1] < 2: return 0., 0.
    l, r = s.x[:, 0], s.x[:, 1]; m, d = ((l + r) / 2) ** 2, ((l - r) / 2) ** 2; both = (l ** 2 + r ** 2).mean() / 2 + 1e-20; return float(d.mean() / (m.mean() + d.mean() + 1e-20)), float(db(m.mean() / both, 1e-9))


def measure(s):
    I, lra, _ = loudness(s); top, true, flat = peaks(s); c = clicks(s); head, tail = quiet(s); w, lost = stereo(s); k, sure = key(s); rms = float(db((s.x ** 2).mean(), 1e-12))
    return {"file": str(s.path), "seconds": round(s.seconds, 3), "rate": s.sr, "channels": s.x.shape[1], "lufs": round(I, 1), "range": round(lra, 1), "peak": round(top, 1), "true_peak": round(true, 1), "crest": round(top - rms, 1), "clipped": flat, "clicks": [round(t, 3) for t in c[:20]], "click_count": len(c),
            **{q: ((round(v, 3) if v > .1 else float(f'{v:.3g}')) if isinstance(v, float) else {b: round(z, 1) for b, z in v.items()}) for q, v in tone(s).items()}, "hum": {str(h): round(v, 1) for h, v in hum(s).items()}, **{q: round(v, 2) for q, v in rhythm(s).items()}, "key": k, "key_sure": round(sure, 2), "arc": [round(v, 1) for v in arc(s)], "repeats": round(repeats(s), 2),
            "seam": {q: round(v, 2) for q, v in seam(s).items()}, "head": round(head, 3), "tail": round(tail, 3), "width": round(w, 2), "mono_loss": round(lost, 1)}
