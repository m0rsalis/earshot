"""Signals whose answer is known. Every measurement is asked about one that has the thing and one that has not."""
import json, unittest, tempfile
from pathlib import Path
import numpy as np, soundfile as sf
from earshot import measure as M
from earshot.audio import Sound, load
from earshot.cli import main
from earshot.judge import against, findings, strangers, takes
from earshot.mix import heard
from earshot.speech import right

SR = 48000
snd = lambda x, sr=SR: Sound(Path("x.wav"), np.asarray(x, float).reshape(len(x), -1), sr)
t = lambda s, sr=SR: np.arange(int(s * sr)) / sr
sine = lambda f, s, a=.5: a * np.sin(2 * np.pi * f * t(s))
rng = lambda k=1: np.random.default_rng(k)


def drums(bpm, s=20, a=.8):
    x = .002 * rng().standard_normal(int(s * SR)); n = int(.08 * SR); hit = a * rng(2).standard_normal(n) * np.exp(-np.arange(n) / (.012 * SR)) * np.minimum(1, np.arange(n) / 30)
    for k in range(int(s * bpm / 60)): i = int(k * 60 / bpm * SR); x[i: i + n] += hit[: len(x) - i]
    return x


def chords(notes, s=.5): return np.concatenate([sum(.15 * np.sin(2 * np.pi * 440 * 2 ** ((q - 9) / 12) * t(s)) for q in c) * np.minimum(1, np.minimum(t(s), s - t(s)) * 50) for c in notes])


class Measures(unittest.TestCase):
    def test_loudness(self):  # the standard's own check: 997 Hz at full scale in one channel is -3.01 LUFS
        for sr in (44100, 48000): self.assertAlmostEqual(M.loudness(snd(np.sin(2 * np.pi * 997 * t(5, sr)), sr))[0], -3.01, delta=.1)
        self.assertAlmostEqual(M.loudness(snd(np.stack([sine(997, 5, .1)] * 2, 1)))[0], -20, delta=.1)
        self.assertLess(M.loudness(snd(sine(40, 5)))[0], M.loudness(snd(sine(1000, 5)))[0] - 4, "deep notes sound quieter")
        self.assertGreater(M.loudness(snd(np.r_[sine(500, 20, .5), sine(500, 20, .05)]))[1], 12); self.assertLess(M.loudness(snd(sine(500, 40)))[1], 1)

    def test_peaks_and_clipping(self):
        x = np.sin(2 * np.pi * SR / 4 * t(1) + np.pi / 4); top, true, _ = M.peaks(snd(x)); self.assertAlmostEqual(top, -3.01, delta=.05); self.assertAlmostEqual(true, 0, delta=.3)
        self.assertEqual(M.peaks(snd(sine(220, 2, .9)))[2], 0); self.assertGreater(M.peaks(snd(np.clip(sine(220, 2, 1.6), -.9, .9)))[2], 1000)

    def test_clicks(self):
        x = sine(220, 4, .3) + .004 * rng().standard_normal(4 * SR); self.assertEqual(M.clicks(snd(x)), []); y = x.copy(); y[SR] += .4; y[2 * SR:] = np.roll(y[2 * SR:], 50) * .2 + .25; c = M.clicks(snd(y)); self.assertTrue(any(abs(q - 1) < .01 for q in c), c); self.assertTrue(any(abs(q - 2) < .01 for q in c), c)
        self.assertEqual(M.clicks(snd(drums(120, 6))), [], "a drum is no click")
        z = x.copy(); n = int(.05 * SR)  # a stick on the beat: one sharp sample, then it rings
        for i in range(0, len(z) - n, SR // 2): z[i + 99] += .4; z[i + 100: i + 100 + n] += .05 * rng(4).standard_normal(n) * np.exp(-np.arange(n) / (.02 * SR))
        self.assertEqual(M.clicks(snd(z)), [], "nor is a stick")

    def test_bands_and_edge(self):
        for f, b in ((40, "sub"), (120, "bass"), (400, "lowmid"), (1000, "mid"), (3000, "presence"), (9000, "air")): v = M.tone(snd(sine(f, 2)))["bands"]; self.assertEqual(max(v, key=v.get), b)
        n = rng().standard_normal(4 * SR); F = np.fft.rfft(n); q = np.fft.rfftfreq(len(n), 1 / SR); F[q > 7000] *= 1e-5; self.assertAlmostEqual(M.tone(snd(.1 * np.fft.irfft(F)))["edge"], 7000, delta=150); self.assertGreater(M.tone(snd(.1 * n))["edge"], 20000)

    def test_hum(self): x = .05 * rng().standard_normal(5 * SR); self.assertLess(max(M.hum(snd(x)).values()), 6); h = M.hum(snd(x + sine(50, 5, .1) + sine(100, 5, .05) + sine(150, 5, .03))); self.assertGreater(h[50], 18); self.assertLess(h[60], 6)

    def test_tempo(self):
        for b in (84, 100, 120, 138, 160): r = M.rhythm(snd(drums(b))); self.assertAlmostEqual(r["tempo"], b, delta=2); self.assertGreater(r["hold"], .5); self.assertAlmostEqual(r["onsets"], b / 60, delta=.3)
        self.assertLess(M.rhythm(snd(.1 * rng().standard_normal(20 * SR)))["hold"], .25, "noise has no beat")

    def test_key(self):
        up = lambda c, k: [[n + k for n in q] for q in c]; major, minor = [[0, 4, 7], [5, 9, 12], [7, 11, 14], [0, 4, 7]], [[0, 3, 7], [5, 8, 12], [7, 10, 14], [0, 3, 7]]
        for k, a, b in ((0, "C major", "C minor"), (2, "D major", "D minor"), (9, "A major", "A minor")): self.assertEqual(M.key(snd(chords(up(major, k) * 3)))[0], a); self.assertEqual(M.key(snd(chords(up(minor, k) * 3)))[0], b)

    def test_repeats(self): r = rng(3); one = [[int(n) for n in r.choice(12, 3, replace=False)] for _ in range(24)]; self.assertGreater(M.repeats(snd(chords(one * 3))), .8); self.assertLess(M.repeats(snd(chords([[int(n) for n in r.choice(12, 3, replace=False)] for _ in range(72)]))), .4)

    def test_seam(self):
        good = M.seam(snd(sine(200, 2))); self.assertLess(good["jump"], 1.2); self.assertLess(abs(good["level"]), .5); bad = M.seam(snd(sine(200, 2.00125) * np.linspace(1, .3, len(t(2.00125))))); self.assertGreater(bad["jump"], 2.5); self.assertGreater(bad["level"], 3)

    def test_silence_and_stereo(self):
        h, q = M.quiet(snd(np.r_[np.zeros(SR // 2), sine(300, 1), np.zeros(SR)])); self.assertAlmostEqual(h, .5, delta=.01); self.assertAlmostEqual(q, 1, delta=.01); a = sine(300, 1); w, l = M.stereo(snd(np.stack([a, -a], 1))); self.assertGreater(w, .99); self.assertLess(l, -40); self.assertEqual(M.stereo(snd(np.stack([a, a], 1)))[0], 0)


class Judges(unittest.TestCase):
    def test_findings(self):
        said = lambda x, r: " ".join(q for _, q in findings(M.measure(snd(x)), r)); self.assertIn("no sound", said(np.zeros(SR), "effect")); self.assertIn("ceiling", said(np.clip(sine(220, 3, 3), -1, 1), "music")); self.assertIn("Quiet", said(sine(400, 3, .001), "voice")); self.assertIn("silence", said(np.r_[np.zeros(SR // 4), sine(400, 1)], "effect")); self.assertIn("starts again", said(sine(200, 2.00125), "loop")); self.assertEqual(said(drums(120, 4, .3), "effect"), "")

    def test_noisiness_is_not_rounded_away(self): a, b = (dict(against(M.measure(snd(sine(300, 3) + k * rng().standard_normal(3 * SR))), [M.measure(snd(sine(300, 3) + .1 * rng().standard_normal(3 * SR)))])[i][:2] for i in range(12)) for k in (.0005, .005)); self.assertGreater(b["noisiness, dB"], a["noisiness, dB"] + 10)

    def test_against(self):
        ref = [M.measure(snd(drums(120, 10, a))) for a in (.3, .32, .34, .31)]; me = M.measure(snd(drums(120, 10, .32))); self.assertEqual([q for q in against(me, ref) if abs(q[3]) > 1.5], []); loud = M.measure(snd(drums(120, 10, .02))); self.assertIn("loudness", against(loud, ref)[0][0] + against(loud, ref)[1][0])
        out = strangers([*ref, me, {**loud, "file": "odd.wav"}]); self.assertTrue(out); self.assertEqual({q[0] for q in out}, {"odd.wav"}); self.assertEqual(strangers([*ref, me]), [])

    def test_takes(self): f = lambda n, a: {**M.measure(snd(drums(120, 6, a))), "file": n}; l = [f("shot1.wav", .3), f("shot2.wav", .33), f("shot3.wav", .28), f("shot4.wav", .06), f("other1.wav", .02)]; o = takes(l); self.assertEqual([(q[0], q[1]) for q in o], [("shot", "shot4.wav")]); self.assertIn("less loud", o[0][2]); self.assertEqual(takes(l[:3]), [])

    def test_heard(self): n = .1 * rng().standard_normal(4 * SR); v = snd(sine(1000, 2, .3) * (np.sin(2 * np.pi * 4 * t(2)) > 0) + .1 * rng(5).standard_normal(2 * SR)); self.assertGreater(heard(v, snd(n), back_db=-40)["middle"], .8); self.assertLess(heard(v, snd(n), back_db=20)["middle"], .2)
    def test_words(self): self.assertEqual(right("Unit ready, sir!", "unit ready sir"), 1); self.assertAlmostEqual(right("move out now", "move now"), 2 / 3); self.assertEqual(right("over there", "hm"), 0)


class Commands(unittest.TestCase):
    def test_all(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); [sf.write(d / f"{n}.wav", x, SR) for n, x in (("a", drums(120, 6, .3)), ("b", sine(200, 2)), ("c", np.clip(sine(220, 3, 3), -1, 1)))]; f = [str(d / f"{n}.wav") for n in "abc"]; o = str(d / "o")
            for c in (["look", *f, "--out", o, "--json", "--refs", f[0]], ["set", str(d), "--table", "--alike"], ["compare", f[0], f[1], "--out", o], ["loop", f[1]], ["heard", f[1], "--over", f[0]], ["join", str(d / "j.wav"), f[0] + "+" + f[1], f[2]]): self.assertEqual(main(c), 0, c)
            self.assertAlmostEqual(load(d / "j.wav").seconds, 9, delta=.01); self.assertEqual(main(["set", f[2], "--strict"]), 1); self.assertTrue((Path(o) / "a.png").stat().st_size > 5000); main(["blind", *f, "--out", o + "/x", "--key", str(d / "key.json"), "--seed", "3"]); k = json.loads((d / "key.json").read_text()); self.assertEqual(sorted(k), ["A", "B", "C"]); self.assertEqual(sorted(k.values()), sorted(f)); self.assertNotIn(".wav", "".join(p.read_text() for p in (Path(o) / "x").glob("*.json")))
            with self.assertRaises(SystemExit): main(["blind", *f, "--out", o + "/y", "--key", o + "/y/key.json"])
            with self.assertRaises(SystemExit): load(d / "none.wav")


if __name__ == "__main__": unittest.main()
