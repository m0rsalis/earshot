"""What a listener who knows nothing would understand. Needs the optional speech package and a model that is already on this computer."""
import difflib, os, re

MODEL = os.environ.get("EARSHOT_MODEL", "mlx-community/whisper-large-v3-turbo")
plain = lambda t: re.sub(r"[^\w' ]+", " ", t.lower(), flags=re.UNICODE).split()


def right(expected, got):
    """Share of the expected words that were understood, in their order."""
    a, b = plain(expected), plain(got); return 1. if not a else sum(q.size for q in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


_model = None
def hear(s, language=None):
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing is fetched behind anybody's back
        try: from mlx_audio.stt.utils import load_model
        except ImportError: raise SystemExit("earshot: understanding speech needs one more package: uv run --with mlx-audio earshot speech ...")
        try: _model = load_model(MODEL)
        except Exception as e: raise SystemExit(f"earshot: the speech model {MODEL} is not on this computer ({type(e).__name__}). Fetch it once with HF_HUB_OFFLINE=0, or name a folder in EARSHOT_MODEL.")
    import mlx.core as mx
    r = _model.generate(mx.array(s.at(16000).astype("float32")), **({"language": language} if language else {})); return r.text.strip()
