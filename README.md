# lab — Lean RSI Research Harness

A simple, lean recursive self-improvement loop driven by Erick's trained ~270M role checkpoints (`thinker`, `tooler`, `coder`):

```
Research (thinker + tooler + coder) -> Train (seeded lab TinyGPT) -> Evaluate (frozen core v1) -> Corpus -> Research
```

No outside or hosted models are used as roles, stand-ins, or fallbacks.

## Role Grammar

The **thinker** reasons in free text and ends each turn with one action line:

- `ACTION: tool <request>` — the **tooler** turns `<request>` into one JSON tool call (`{"tool": "...", "args": {...}}`).
- `ACTION: code <request>` — the **coder** writes a Python script and runs it in the sandbox (`write_and_run`).
- `ACTION: train {"hypothesis": "...", "config": {"lr": ..., "steps": ..., "hidden": ..., "layers": ..., "heads": ..., "seq_len": ..., "batch": ...}, "sources": [...]}` — launches a deterministic training job with the exact requested config. Truncated JSON, missing keys, or bad values are rejected with an explicit parse error back to the thinker (never silently defaulted).
- `ACTION: done` — ends the research phase.

## Role Checkpoints

By default each role resolves from `~/pt/roles/<role>/best.pt` (`LAB_ROLES_DIR`, default `~/pt/roles`). Override per role via CLI flags (`--thinker`, `--tooler`, `--coder`) or env vars (`LAB_THINKER_CKPT`, `LAB_TOOLER_CKPT`, `LAB_CODER_CKPT`). Checkpoints with `config.model` (`slm270` format: RoPE rotate-half, GQA, QK-norm, fused `gate_up`, tied head) load directly via `lab/slm_loader.py` with no `LAB_ROLE_LOADER` required.

For offline tests and dry runs, pass `--scripted-roles roles.json` (`{"thinker": [...], "tooler": [...], "coder": [...]}`).

## Searchable Memory Corpus

Every cycle writes a record to `corpus.jsonl` in the thinker's free-text + `ACTION:`/`OBSERVATION:`/`RESULT:` format and indexes it in `corpus.sqlite` (SQLite FTS5/BM25). During research, the thinker queries past experiments via `search_corpus`, `read_record`, `list_episodes`, `read_episode`, and `list_recent`. Search boosts records that contain reasoning and frozen-holdout evals, and caps hits per `run_id` (`max_per_run`, default 2) so bulk records from one run never dominate. Seed from legacy `lab-corpus/records.jsonl` with `python scripts/seed_corpus.py --src ... --dst ~/data/lab/corpus.jsonl`.

## Deterministic Training & Frozen Eval

- `lab/train/loop.py` seeds Python, PyTorch, CUDA, and batch `torch.Generator` deterministically from `config.seed` (or a SHA-256 hash of canonical config + sources). Same config -> bitwise-identical weights and metrics.
- `lab/evals.py` evaluates checkpoints against the read-only `core` v1 suite (`lm_confirm.jsonl` -> `confirm_ppl`, lower is better, plus `tune`/`ood` PPL and HellaSwag/ARC-Easy/PIQA mini slices). Only `confirm_source == "frozen_holdout"` can promote `champion.json`.

## Running on DGX Spark (5 cycles)

```bash
LAB_TRAIN_DEVICE=cuda LAB_ALLOW_NETWORK=0 \
python -m lab run \
  --cycles 5 \
  --thinker ~/pt/roles/thinker/best.pt \
  --tooler ~/pt/roles/tooler/best.pt \
  --coder ~/pt/roles/coder/best.pt \
  --corpus ~/data/lab/corpus.jsonl \
  --run-dir runs/spark-5cycles
```

Other CLI commands:

```bash
python -m lab status --run-dir runs/spark-5cycles
python -m lab promote --run-dir runs/spark-5cycles
python -m lab search --corpus ~/data/lab/corpus.jsonl --query "learning rate" --limit 8
```

## Env

| Variable | Meaning |
|---|---|
| `LAB_ROLES_DIR` | default role directory (default `~/pt/roles`, resolves `<role>/best.pt`) |
| `LAB_THINKER_CKPT` / `LAB_TOOLER_CKPT` / `LAB_CODER_CKPT` | per-role checkpoint path overrides |
| `LAB_ROLE_LOADER` | optional `module:fn` hook returning a `.generate(prompt, max_new_tokens=...)` runner |
| `LAB_TOKENIZER` | optional `tokenizer.json` override for `.pt` role checkpoints |
| `LAB_CORPUS_PATH` | shared JSONL corpus path (default `<run-dir>/corpus.jsonl`) |
| `LAB_DATA_CACHE` | allowlisted HF text cache (default `~/data/lab`) |
| `LAB_ALLOW_NETWORK` | `0` disables Hub downloads on cache miss |
| `LAB_TRAIN_DEVICE` | `cpu` (default) or `cuda` for training jobs |
| `LAB_ROLE_DEVICE` | `cpu` or `cuda` for role model inference |
| `LAB_GPU_LOCK` | GPU lock file (default `/tmp/lab-gpu.lock` via CLI) |

## Tests

```bash
pytest -v
```
