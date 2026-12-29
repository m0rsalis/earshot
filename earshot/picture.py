"""One picture of a sound that can be read without hearing it: the wave with its loudness, the spectrogram, the harmony, and where beats and faults are."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import stft
from . import measure as M

MAP = np.array([[8, 8, 20], [40, 16, 90], [120, 28, 109], [200, 60, 76], [245, 130, 48], [250, 200, 80], [252, 255, 220]], float)
INK, DIM, BACK, LINE = (232, 232, 224), (150, 150, 145), (18, 19, 22), (60, 62, 68)
heat = lambda v: np.stack([np.interp(np.clip(v, 0, 1) * (len(MAP) - 1), range(len(MAP)), MAP[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
font = lambda n: ImageFont.load_default(size=n)
FREQ = (40, 100, 250, 600, 1500, 4000, 10000)


def spectrogram(s, w, h, lo=30, hi=16000):
    n = 4096 if s.seconds > 3 else 1024; x = s.mono; x = np.pad(x, (0, max(0, n * 2 - len(x)))); hop = max(32, min(n // 2, len(x) // w)); f, _, Z = stft(x, s.sr, nperseg=n, noverlap=n - hop, boundary=None, padded=False); v = 20 * np.log10(np.abs(Z) + 1e-9)
    e = np.geomspace(lo, min(hi, s.sr / 2), h + 1); i = np.clip(np.searchsorted(f, e), 0, len(f) - 1); g = np.array([v[a: max(a + 1, b)].max(axis=0) for a, b in zip(i, i[1:])]); t = np.linspace(0, g.shape[1], w + 1).astype(int); g = np.stack([g[:, a: max(a + 1, b)].max(axis=1) for a, b in zip(t, t[1:])], axis=1); return np.clip((g - g.max() + 80) / 80, 0, 1)[::-1]


def draw(s, m, title=None, notes=(), W=1500):
    L, R = 70, 20; w = W - L - R; hs = [150, 380, 110]; H = 64 + sum(hs) + 3 * 34 + 24 * max(1, len(notes)) + 20; im = Image.new("RGB", (W, H), BACK); d = ImageDraw.Draw(im); T = max(s.seconds, 1e-3); X = lambda t: L + t / T * w
    d.text((L, 14), title or s.path.name, INK, font(22)); d.text((L, 42), f"{m['seconds']} s   {m['lufs']} LUFS   range {m['range']} LU   peak {m['true_peak']} dBFS   " + (f"{m['tempo']:.0f} beats a minute (held {m['hold']})   {m['key']}" if m["seconds"] >= 5 else f"brightness {m['centroid']:.0f} Hz"), DIM, font(15)); y = 72
    # the wave, and over it the loudness of every moment
    x = np.abs(s.x).max(axis=1); t = np.linspace(0, len(x), w + 1).astype(int); mid = y + hs[0] // 2
    for i, (a, b) in enumerate(zip(t, t[1:])): v = x[a: max(a + 1, b)].max(initial=0) * hs[0] / 2; d.line([(L + i, mid - v), (L + i, mid + v)], (78, 112, 140))
    p = (M._weight(s.x, s.sr) ** 2).sum(axis=1); q = np.array([z.mean() if len(z) else 0 for z in np.array_split(p, min(300, max(8, int(T * 10))))]); v = np.clip((-.691 + M.db(q) + 50) / 50, 0, 1); d.line([(L + (i + .5) / len(v) * w, y + hs[0] * (1 - z)) for i, z in enumerate(v)], (250, 200, 80), 2)
    for l in (0, -20, -40): d.text((L - 8, y + hs[0] * -l / 50), f"{l}", (190, 155, 70), font(12), anchor="rm")
    d.text((L, y + hs[0] + 3), "wave, and loudness in LUFS (yellow)", DIM, font(13))
    for c in m["clicks"]: d.line([(X(c), y), (X(c), y + hs[0])], (255, 70, 70)); d.text((X(c), y), "click", (255, 110, 110), font(12), anchor="mb")
    y += hs[0] + 34; hi = min(16000, s.sr / 2); im.paste(Image.fromarray(heat(spectrogram(s, w, hs[1]))), (L, y))
    for f in FREQ:
        if f < hi: Y = y + hs[1] * (1 - np.log(f / 30) / np.log(hi / 30)); d.line([(L - 5, Y), (L, Y)], DIM); d.text((L - 8, Y), f"{f}" if f < 1000 else f"{f / 1000:g}k", DIM, font(12), anchor="rm")
    n = next(z for z in (.05, .1, .25, .5, 1, 2, 5, 10, 20, 30, 60, 120) if T / z <= 16)
    for i in range(int(T / n) + 1): d.line([(X(i * n), y + hs[1]), (X(i * n), y + hs[1] + 5)], DIM); d.text((X(i * n), y + hs[1] + 6), f"{i * n:g} s", DIM, font(12), anchor="mt")
    y += hs[1] + 34; C = M.chroma(s)[::-1]; im.paste(Image.fromarray(heat(C)).resize((w, hs[2]), Image.NEAREST), (L, y))
    for i, k in enumerate(M.KEYS[::-1]): d.text((L - 8, y + (i + .5) * hs[2] / 12), k, DIM, font(10), anchor="rm")
    d.text((L, y + hs[2] + 3), "harmony: which notes sound", DIM, font(13)); y += hs[2] + 34
    for k, t in notes: d.text((L, y), f"{k}: {t}", {"fault": (255, 110, 110), "odd": (250, 200, 80)}.get(k, DIM), font(15)); y += 24
    if not notes: d.text((L, y), "nothing stands out", DIM, font(15))
    return im


def side_by_side(ims):
    H = max(i.height for i in ims); o = Image.new("RGB", (sum(i.width for i in ims), H), BACK); x = 0
    for i in ims: o.paste(i, (x, 0)); x += i.width
    return o
