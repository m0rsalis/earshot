"""From numbers to sentences. What is wrong for sure, what is unusual for this kind of sound, and how a sound differs from its references."""
import numpy as np
from .measure import BANDS

# What a sound is for decides what is a fault. lufs: usual loudness; seam: it runs in a loop; click: a click is a fault (a gun shot is one)
ROLES = {
    "music": {"lufs": (-20, -10), "seam": False, "click": True, "tail": 4.}, "loop": {"lufs": (-36, -10), "seam": True, "click": True, "tail": .05},
    "effect": {"lufs": (-40, -6), "seam": False, "click": False, "tail": .5}, "voice": {"lufs": (-26, -12), "seam": False, "click": True, "tail": .5},
}
WEIGHT = {"fault": 0, "odd": 1, "note": 2}


def findings(m, role="effect"):
    """[(weight, sentence)]: 'fault' is audible damage, 'odd' is worth a listen, 'note' is only good to know."""
    R, o = ROLES[role], []; say = lambda w, t: o.append((w, t))
    if not np.isfinite(m["lufs"]): return [("fault", "There is no sound in it.")]
    if m["clipped"] > 8: say("fault" if m["clipped"] > .0005 * m["seconds"] * m["rate"] else "odd", f"The wave is cut off at the ceiling in {m['clipped']} samples: it distorts.")
    if m["true_peak"] > 0: say("odd", f"It rises to {m['true_peak']:+.1f} dBFS between the samples and may distort on some devices.")
    if R["click"] and m["click_count"]: say("fault" if m["click_count"] > 2 else "odd", f"{m['click_count']} clicks, the first at {', '.join(f'{t:.2f}' for t in m['clicks'][:5])} s.")
    lo, hi = R["lufs"]
    if m["seconds"] > .5 and m["lufs"] < lo: say("odd", f"Quiet for this kind of sound: {m['lufs']} LUFS, usual are {lo} to {hi}.")
    if m["seconds"] > .5 and m["lufs"] > hi: say("odd", f"Loud for this kind of sound: {m['lufs']} LUFS, usual are {lo} to {hi}.")
    for h in ("50", "60"):
        if m["hum"][h] > 18 and role != "music": say("odd", f"A steady hum at {h} Hz stands {m['hum'][h]:.0f} dB above its surroundings.")
    if m["edge"] and m["edge"] < min(9000, m["rate"] * .42) and role != "effect" and m["centroid"] > 300: say("odd", f"Nothing above {m['edge'] / 1000:.1f} kHz: it sounds dull or was compressed hard.")
    b = m["bands"]
    if role == "music" and b["bass"] < -14: say("odd", f"Little bass: {b['bass']} dB of the whole.")
    if role != "effect" and b["presence"] > -4: say("odd", f"Sharp: most of it lies between 2 and 6 kHz ({b['presence']} dB of the whole).")
    if role == "music" and max(b["lowmid"], b["mid"]) > -2 and b["presence"] < -16: say("odd", "Muddy: nearly everything lies between 200 and 2000 Hz, with little above.")
    if role == "music" and m["seconds"] > 20 and m["range"] < 3: say("odd", f"Hardly any dynamics: loud and quiet parts differ by {m['range']} LU.")
    if role == "music" and m["repeats"] > .8: say("odd", f"{m['repeats'] * 100:.0f}% of it repeats something heard before.")
    if R["seam"]:
        q = m["seam"]
        if q["jump"] > 2.5: say("fault", f"It clicks where it starts again: the wave jumps {q['jump']:.1f} times as far as it usually does.")
        if abs(q["level"]) > 3: say("odd", f"One hears it start again: {q['level']:+.1f} dB from the end to the beginning.")
        if q["colour"] > .35: say("odd", f"One hears it start again: end and beginning differ in colour ({q['colour']:.2f} of 1).")
    if m["head"] > (.03 if role in ("effect", "loop") else .3): say("odd", f"It begins with {m['head'] * 1000:.0f} ms of silence: whatever starts it will seem slow.")
    if m["tail"] > R["tail"]: say("note", f"It ends with {m['tail']:.1f} s of silence.")
    if m["channels"] > 1 and m["mono_loss"] < -4.5: say("odd", f"Through one loudspeaker {-m['mono_loss']:.1f} dB of it cancel out.")
    return sorted(o, key=lambda q: WEIGHT[q[0]])


# what is compared with references: the name, how to read it, and the smallest difference one would hear or notice
TRAITS = {
    "loudness, LUFS": (lambda m: m["lufs"], 1.), "loudness range, LU": (lambda m: m["range"], 1.5), "punch (crest), dB": (lambda m: m["crest"], 1.5),
    **{f"{b} {BANDS[b][0]}-{BANDS[b][1]} Hz, dB": (lambda m, b=b: max(m["bands"][b], -36.), 1.5) for b in BANDS},
    "brightness, octaves": (lambda m: float(np.log2(max(m["centroid"], 20) / 1000)), .2), "noisiness, dB": (lambda m: float(10 * np.log10(max(m["flatness"], 1e-7))), 3.), "tempo, beats a minute": (lambda m: m["tempo"], 4.),
    "beat is held, 0-1": (lambda m: m["hold"], .1), "new sounds a second": (lambda m: m["onsets"], .7), "repeats, share": (lambda m: m["repeats"], .12), "width, 0-1": (lambda m: m["width"], .06),
}
LONG = {"loudness range, LU", "tempo, beats a minute", "beat is held, 0-1", "repeats, share"}  # mean nothing in a short effect


def against(m, refs):
    """How a sound differs from a group: [(trait, its value, middle of the group, how far outside in units of the group's own spread)], farthest first."""
    out = []; short = m["seconds"] < 8 or np.median([r["seconds"] for r in refs]) < 8
    for n, (f, least) in TRAITS.items():
        if short and n in LONG: continue
        v = np.array([f(r) for r in refs], float); v = v[np.isfinite(v)]; me = f(m)
        if not len(v) or not np.isfinite(me): continue
        mid = float(np.median(v)); wide = max(least, 1.4826 * float(np.median(np.abs(v - mid)))) if len(v) > 2 else least * (1 if len(v) == 1 else 1.5); out.append((n, round(me, 2), round(mid, 2), round((me - mid) / wide, 1)))
    return sorted(out, key=lambda q: -abs(q[3]))


def strangers(ms, limit=3.5):
    """Who does not fit into a set of sounds that should belong together: [(file, trait, value, middle, distance)]."""
    out = []
    if len(ms) < 5: return out
    for i, m in enumerate(ms): out += [(m["file"], *q) for q in against(m, ms[:i] + ms[i + 1:]) if abs(q[3]) >= limit]
    return sorted(out, key=lambda q: -abs(q[4]))


def takes(ms, louder=4., brighter=.7):
    """Takes of the same sound (shot1, shot2, shot3) should be told apart, but not by one being far louder or duller. [(family, file, sentence)]"""
    import re
    from pathlib import Path
    fam = {}
    for m in ms: fam.setdefault(re.sub(r"[-_ ]?\d+$", "", Path(m["file"]).stem), []).append(m)
    out = []
    for n, l in fam.items():
        if len(l) < 3: continue
        for what, f, least, unit in (("loud", lambda m: m["lufs"], louder, "LU"), ("bright", lambda m: float(np.log2(max(m["centroid"], 20))), brighter, "octaves")):
            v = np.array([f(m) for m in l]); mid = float(np.median(v)); out += [(n, m["file"], f"{abs(x - mid):.1f} {unit} {'more' if x > mid else 'less'} {what} than the other takes") for m, x in zip(l, v) if np.isfinite(x) and abs(x - mid) > least]
    return out
