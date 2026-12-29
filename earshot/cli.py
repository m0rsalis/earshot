"""earshot look | set | compare | join | loop | heard | speech | blind"""
import argparse, json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .audio import find, load
from .judge import ROLES, against, findings, strangers, takes
from .measure import measure
from .mix import heard

one = lambda p: measure(load(p))
def _one(p):
    try: return one(p)
    except SystemExit as e: return {"file": str(p), "error": str(e)}


def many(paths):
    l = find(paths)
    if not l: raise SystemExit("earshot: no sounds there")
    if len(l) < 4: r = [_one(p) for p in l]
    else:
        with ProcessPoolExecutor(4) as ex: r = list(ex.map(_one, l, chunksize=4))
    for m in r:
        if "error" in m: print(m["error"], file=sys.stderr)
    r = [m for m in r if "error" not in m]
    if not r: raise SystemExit("earshot: none of them could be read")
    return r


def out(path): p = Path(path); p.mkdir(parents=True, exist_ok=True); return p


def look(a):
    from .picture import draw
    o = out(a.out); refs = many(a.refs) if a.refs else None
    for p in find(a.files):
        s = load(p); m = measure(s); f = findings(m, a.role); q = o / (p.stem + ".png"); draw(s, m, notes=f).save(q); print(f"{p}\n  picture: {q}\n  {m['seconds']} s, {m['lufs']} LUFS, range {m['range']} LU, true peak {m['true_peak']}" + (f", {m['tempo']:.0f} beats a minute, {m['key']}" if m["seconds"] >= 5 else ""))
        for k, t in f or [("note", "nothing stands out")]: print(f"  {k}: {t}")
        if refs: rows([r for r in against(m, refs) if abs(r[3]) >= 1] or [("no difference one would notice", "", "", "")], "this", "references")
        if a.json: (o / (p.stem + ".json")).write_text(json.dumps({**m, "findings": f}, indent=1))


def join(a):
    """Layers with +, one after another with a space: join song.wav intro-bass.m4a+intro-drums.m4a verse-bass.m4a+verse-drums.m4a"""
    import numpy as np, soundfile as sf
    l = []
    for part in a.parts:
        S = [load(p) for p in part.split("+")]
        if len({s.sr for s in S}) > 1: raise SystemExit("earshot: layers with different sample rates: " + part)
        n, ch = max(len(s.x) for s in S), max(s.x.shape[1] for s in S); l.append((S[0].sr, sum(np.pad(s.x if s.x.shape[1] == ch else np.repeat(s.x, ch, 1), ((0, n - len(s.x)), (0, 0))) for s in S)))
    if len({r for r, _ in l}) > 1 or len({x.shape[1] for _, x in l}) > 1: raise SystemExit("earshot: the parts differ in sample rate or channels")
    x = np.concatenate([v for _, v in l]); sf.write(a.target, x, l[0][0], subtype="FLOAT"); print(f"{a.target}: {len(x) / l[0][0]:.1f} s, peak {np.abs(x).max():.2f}")


def rows(l, x, y): print(f"  {'':28}{x:>10}{y:>12}{'distance':>10}"); [print(f"  {n:28}{v!s:>10}{w!s:>12}{z!s:>10}") for n, v, w, z in l]


def group(a):
    ms = many(a.files); ms.sort(key=lambda m: m["lufs"]); bad = [(m, findings(m, a.role)) for m in ms]; print(f"{len(ms)} sounds, {ms[0]['lufs']} to {ms[-1]['lufs']} LUFS, middle {ms[len(ms) // 2]['lufs']}")
    if a.table: [print(f"  {m['lufs']:>7} LUFS {m['seconds']:>8.2f} s {m['centroid']:>7.0f} Hz  {m['file']}") for m in ms]
    for w in ("fault", "odd"):
        l = [(m["file"], t) for m, f in bad for k, t in f if k == w]; print(f"\n{w}: {len(l)}"); [print(f"  {Path(p).name}: {t}") for p, t in l[: a.most]]; len(l) > a.most and print(f"  and {len(l) - a.most} more")
    l = takes(ms) if a.role == "effect" else []; print(f"\ntakes that fall out of their family: {len(l)}"); [print(f"  {Path(p).name}: {t}") for _, p, t in l[: a.most]]
    if not a.alike: return 1 if a.strict and any(k == "fault" for _, f in bad for k, _ in f) else 0
    l = strangers(ms); print(f"\ndoes not fit the rest: {len(l)}"); [print(f"  {Path(p).name}: {n} {v}, the others {w}") for p, n, v, w, _ in l[: a.most]]; len(l) > a.most and print(f"  and {len(l) - a.most} more")
    if a.json: Path(a.json).write_text(json.dumps(ms, indent=1))
    return 1 if a.strict and any(k == "fault" for _, f in bad for k, _ in f) else 0


def compare(a):
    from .picture import draw, side_by_side
    A, B = load(a.a), load(a.b); m, n = measure(A), measure(B); q = out(a.out) / f"{A.path.stem}-{B.path.stem}.png"; side_by_side([draw(A, m, "A: " + A.path.name, findings(m, a.role), 1100), draw(B, n, "B: " + B.path.name, findings(n, a.role), 1100)]).save(q); print(f"picture: {q}"); rows([r for r in against(m, [n]) if abs(r[3]) >= 1] or [("no difference one would notice", "", "", "")], "A", "B")


def loop(a):
    for m in many(a.files): q = m["seam"]; bad = [t for _, t in findings(m, "loop") if "start" in t]; print(f"{Path(m['file']).name}: " + (" ".join(bad) or "no seam to hear") + f" (jump {q['jump']}, {q['level']:+} dB, colour {q['colour']})")


def masked(a):
    b = load(a.back)
    for p in find(a.files): r = heard(load(p), b, a.gain, a.back_gain); print(f"{p.name}: {r['middle']} clear, {r['worst']} at the worst moment" + ("  HARD TO FOLLOW" if r["middle"] < .45 else ""))


def speech(a):
    from .speech import hear, right
    want = json.loads(Path(a.texts).read_text()) if a.texts else {}; got = []
    for p in find(a.files): t = hear(load(p), a.language); w = want.get(p.stem) or want.get(p.name); r = right(w, t) if w else None; got.append(r); print(f"{p.name}: " + (f"{r * 100:.0f}% understood, " if w else "") + f'"{t}"' + (f'  should be "{w}"' if w and r < 1 else ""))
    v = [r for r in got if r is not None]; v and print(f"\n{sum(v) / len(v) * 100:.0f}% of the words over {len(v)} lines")


def blind(a):
    """Takes the names away, so that whoever judges cannot know which one is new."""
    from .picture import draw
    l = find(a.files); o = out(a.out); k = list(range(len(l))); (random.Random(a.seed) if a.seed is not None else random.SystemRandom()).shuffle(k); key = {}
    for i, j in enumerate(k): n = chr(65 + i) if len(l) <= 26 else f"S{i + 1}"; s = load(l[j]); m = measure(s); key[n] = str(l[j]); draw(s, m, "Sound " + n, findings(m, a.role)).save(o / f"{n}.png"); (o / f"{n}.json").write_text(json.dumps({**{q: v for q, v in m.items() if q != "file"}, "findings": findings(m, a.role)}, indent=1))
    p = Path(a.key); p.parent.mkdir(parents=True, exist_ok=True)
    if p.resolve().is_relative_to(o.resolve()): raise SystemExit("earshot: the key must not lie beside the pictures")
    p.write_text(json.dumps(key, indent=1)); print(f"{len(l)} sounds without names in {o}. The key is in {p}: open it only after the verdict.")


def main(argv=None):
    P = argparse.ArgumentParser(prog="earshot", description="Judge sounds without hearing them."); S = P.add_subparsers(dest="cmd", required=True)
    def add(name, f, text, files=True, role="effect"):
        q = S.add_parser(name, help=text); q.set_defaults(f=f)
        if files: q.add_argument("files", nargs="+")
        if role: q.add_argument("--role", choices=list(ROLES), default=role, help="what the sound is for")
        return q
    q = add("look", look, "one picture and a verdict for each sound"); q.add_argument("--out", default="out"); q.add_argument("--refs", nargs="+", help="sounds it should be like"); q.add_argument("--json", action="store_true")
    q = add("set", group, "faults, and who does not fit, in a folder"); q.add_argument("--table", action="store_true"); q.add_argument("--alike", action="store_true", help="all of them are the same kind of sound: say who does not fit"); q.add_argument("--json"); q.add_argument("--most", type=int, default=20); q.add_argument("--strict", action="store_true", help="fail when there is a fault, for a build")
    q = add("compare", compare, "two sounds side by side", files=False); q.add_argument("a"); q.add_argument("b"); q.add_argument("--out", default="out")
    q = add("join", join, "layers and sections into one file, to judge music that a game puts together itself", files=False, role=None); q.add_argument("target"); q.add_argument("parts", nargs="+")
    add("loop", loop, "does one hear where a loop starts again", role=None)
    q = add("heard", masked, "is it clear while something else plays", role=None); q.add_argument("--over", dest="back", required=True); q.add_argument("--gain", type=float, default=0, help="dB for the sound in front"); q.add_argument("--back-gain", type=float, default=0, help="dB for the one behind")
    q = add("speech", speech, "what a listener would understand", role=None); q.add_argument("--texts", help="JSON: file name to the words it should say"); q.add_argument("--language")
    q = add("blind", blind, "take the names away for a fair verdict"); q.add_argument("--out", default="out/blind"); q.add_argument("--key", default="out/key.json"); q.add_argument("--seed", type=int)
    a = P.parse_args(argv); return a.f(a) or 0


if __name__ == "__main__": sys.exit(main())
