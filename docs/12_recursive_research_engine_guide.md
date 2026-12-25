# 12. Recursive research engine guide (NOVARQ RESEARCH ENGINE-1)

`src/novarq/recursive_engine/`. This is scientific experiment automation. It is **not**
self-modification: the engine changes configuration values from an allow-list, trains new
candidate models from scratch in a sandbox, and *recommends*. A human decides.

## Stages

| stage | implementation |
|---|---|
| A Observe | `observe()` reads the registry row, config and `eval/report_val.json` + per-item results |
| B Diagnose | `diagnose()` threshold rules: poor retrieval (cross-segment EM < 0.5), long-range decay, overwrite failure, interference, generalisation gap, weak reasoning, failed stability checks, throughput < 0.6× baseline, failed run |
| C Hypothesize | `hypothesize()` fixed templates; each hypothesis has problem, change, expected result, measurement, potential regression, required resources |
| D Design | `design()` applies the change to the parent config, checks the allow-list and value ranges (`safety/policy.py`), schema-validates, enforces the parameter quota (≤ +5% vs parent, ≤ 20M) and the sandbox output path |
| E Execute | `execute()` runs `scripts/train.py` and `scripts/evaluate.py` as subprocesses with a sanitised environment (no tokens or keys, `NOVARQ_RESEARCH_AGENT=1`) and a timeout. At most 2 runs per cycle. Only with `--execute` |
| F Evaluate | `evaluate_candidate()` paired bootstrap on the *same* validation items vs the parent, LM-loss non-regression, stability checks |
| G Verify | optional repeat with another seed (`--verify-seed`) |
| H Record | `experiments/results/<cycle>.json`, registry decision, registry event, hash-chained audit log |
| I Recommend | `recommend_promotion` only if all pre-registered criteria pass |
| J Human approval | `scripts/approve_promotion.py` (interactive TTY, typed confirmation phrase, refuses inside agent processes) |

## Commands

```bash
python scripts/research_cycle.py --parent rim0-rim-s1234 --baseline rim0-baseline-s1234            # dry run (plan only)
python scripts/research_cycle.py --parent rim0-rim-s1234 --baseline rim0-baseline-s1234 --execute  # trains 1 candidate
python scripts/approve_promotion.py --request model_registry/requests/promo-XXXX.json --approver "Founder"
```

## Hard limits

The engine cannot approve promotions, write `model_registry/production.json`, delete protected
versions, change permissions, read secrets (it never receives them), purchase compute, change
billing, or disable its own checks (the policy lives outside the sandbox, and candidate configs
cannot change paths or policy). It never uses the test split. Generated experiments are
*configuration only*. The engine generates and executes no code.
