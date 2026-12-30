# Notes for the LLM reviewer

The reviewer ([biwbass/llm-reviewer](https://github.com/biwbass/llm-reviewer))
reads this file from the base branch.

## How this repo works

- Python tools that measure how close a local MLX model gets to the memory
  ceiling on an Apple-silicon Mac. `monitor.py` watches a process from the
  outside; `serve_kv.py` and `profiler.py` host `mlx_lm.server` in-process
  to read MLX's own counters; `profiler.py` adds Prometheus `/metrics`.
- MLX is Apple-silicon only. Off a Mac, `profiler.py` imports with
  `mx = None` and guards the model-server path, so CI on Linux runners still
  covers the rest. That's deliberate.
- Dependencies are managed with `uv` (`uv.lock` is generated).

## The reviewer's own workflow

- `.github/workflows/llm-review.yml` calls a reusable workflow in
  `biwbass/llm-reviewer`, which isn't in this repo.
- It needs no `secrets:` block: the router key is in the
  runner's environment, and the review App's key comes from OpenBao at run
  time, for which the caller grants `id-token: write`.
- It already skips drafts and PRs from forks.
- `main` requires its "LLM review" check, which fails only on a change
  request; admins can override.

## What's worth a comment

- Memory numbers that are mislabelled or mixed up: RSS vs. footprint, MLX
  active vs. cache vs. peak, wired vs. compressed.
- Code that breaks the off-Mac import path the tests rely on.
- `/metrics` or `/api/snapshot` exposed without the token when one is set.
