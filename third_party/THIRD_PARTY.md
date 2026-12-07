# Third-party code

Upstream code is referenced, not re-hosted.

| path | what | used for | how to get it |
|---|---|---|---|
| `third_party/kimia_infer` | symlink → `<Kimi-Audio checkout>/kimia_infer` (gitignored) | every Kimi-Audio path: `acs/loads.py`, `attacks/cloak/kimi_mel_common.py`, `defenses/denoise.py`, `attacks/cloak/eval/inloop_eval.py`, Kimi crafters/evals | `bash third_party/setup_kimia_infer.sh [existing checkout]` (clones https://github.com/MoonshotAI/Kimi-Audio into `third_party/Kimi-Audio` by default) |
| `third_party/spirit-breaking` | git submodule | SPIRIT reference for the Mel-Denoise baseline (`defenses/denoise.py` is a log-Mel adaptation of its denoise eval); nothing imports it | `git submodule update --init --recursive` |

`kimia_infer` imports itself absolutely (`from kimia_infer.models ...`), so its checkout must also be on
`sys.path`; `acs/paths.ensure_kimi_on_path()` does that from `KIMI_SRC` (default `third_party/Kimi-Audio`).
The repo imports it as `third_party.kimia_infer` on purpose: the Kimi defenses/cloak monkey-patch
`KimiAPromptManager` through that module path, so keep a single import path per process.
