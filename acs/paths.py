"""Machine-specific locations, resolved from the environment (see .env.example) with repo-relative
defaults. Import this instead of hard-coding absolute paths, so the repo runs from any checkout.

    CLOAK_REPO       repo root (default: the directory containing acs/)
    KIMI_SRC         Kimi-Audio source checkout holding `kimia_infer/`
                     (default: third_party/Kimi-Audio, created by third_party/setup_kimia_infer.sh)
    KIMI_MODEL_PATH  Kimi-Audio-7B-Instruct weights dir or HF id
    CLOAK_CACHE      scratch cache for large intermediate tensors (default: <repo>/.cache)
"""
import os

REPO = os.environ.get("CLOAK_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIMI_SRC = os.environ.get("KIMI_SRC") or os.path.join(REPO, "third_party", "Kimi-Audio")
KIMI_MODEL_PATH = os.environ.get("KIMI_MODEL_PATH") or "moonshotai/Kimi-Audio-7B-Instruct"
CACHE_DIR = os.environ.get("CLOAK_CACHE") or os.path.join(REPO, ".cache")


def ensure_kimi_on_path():
    """kimia_infer imports itself absolutely (`from kimia_infer.models ...`), so its checkout must be on
    sys.path even when the repo imports it as `third_party.kimia_infer` (see third_party/THIRD_PARTY.md).
    No-op when the checkout is absent (e.g. kimia_infer pip-installed into the Kimi venv)."""
    import sys
    if os.path.isdir(os.path.join(KIMI_SRC, "kimia_infer")) and KIMI_SRC not in sys.path:
        sys.path.append(KIMI_SRC)
