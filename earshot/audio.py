"""Reading a sound file, whatever the format: libsndfile first, then what the system brings along."""
import shutil, subprocess, tempfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

KINDS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".aif", ".aiff", ".caf", ".opus"}


@dataclass
class Sound:
    path: Path
    x: np.ndarray  # samples by channels, -1 to 1
    sr: int

    @property
    def seconds(self): return len(self.x) / self.sr

    @property
    def mono(self): return self.x.mean(axis=1)

    def at(self, sr):
        """One channel at another sample rate."""
        if sr == self.sr: return self.mono
        g = np.gcd(sr, self.sr)
        return resample_poly(self.mono, sr // g, self.sr // g)


def load(path):
    path = Path(path)
    if not path.is_file(): raise SystemExit(f"earshot: no such file: {path}")
    try:
        x, sr = sf.read(path, always_2d=True, dtype="float64")
        return Sound(path, x, sr)
    except sf.LibsndfileError:
        pass
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.wav"
        if shutil.which("afconvert"): cmd = ["afconvert", "-f", "WAVE", "-d", "LEF32", str(path.resolve()), str(out)]
        elif shutil.which("ffmpeg"): cmd = ["ffmpeg", "-v", "error", "-i", str(path.resolve()), "-c:a", "pcm_f32le", str(out)]
        else: raise SystemExit(f"earshot: cannot read {path.suffix} files here: neither afconvert nor ffmpeg is installed")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode or not out.exists(): raise SystemExit(f"earshot: cannot read {path}: {r.stderr.strip()[:200]}")
        x, sr = sf.read(out, always_2d=True, dtype="float64")
    return Sound(path, x, sr)


def find(paths):
    """Every sound in the given files and folders, sorted."""
    out = []
    for p in map(Path, paths):
        if p.is_dir(): out += [q for q in p.rglob("*") if q.suffix.lower() in KINDS and not q.name.startswith(".")]
        else: out.append(p)
    return sorted(set(out))
