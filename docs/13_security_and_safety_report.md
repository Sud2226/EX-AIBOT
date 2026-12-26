# 13. Security and safety report

| requirement | implementation | verified by |
|---|---|---|
| No secrets in source | none exist. `.env.example` holds no keys and `.env` is gitignored | bandit; manual review |
| Environment-based credentials | the only credential ever needed (GitHub token in notebooks) is read from notebook secrets | notebook code |
| Restricted filesystem access (engine) | `EnginePolicy.check_path`: candidate output must be inside `artifacts/research_sandbox` | `test_policy_rejects_disallowed_changes`, `test_design_is_sandboxed_and_validated` |
| Validate datasets/files | allow-listed URLs, pinned revisions, SHA-256 verification, manifest checks, offset integrity checks | `test_data.py` |
| Checkpoint integrity | atomic writes, SHA-256 sidecars, post-save validation | `test_checkpoint.py` |
| No arbitrary code execution by agents | the engine emits config diffs only (allow-listed keys); subprocess argv is fixed, no shell | code review, bandit (B603/B404 justified) |
| Resource quotas | parameter cap and growth limit, step cap, wall-clock timeout, max 2 runs per cycle, cost cap ₹0 | `ResourceQuota` |
| Audit logs | append-only, SHA-256 hash-chained `audit.jsonl` (train start/end, cycles, promotion requests and approvals, blocked approvals) | `test_audit_chain_detects_tampering` |
| Restricted promotion | interactive TTY + confirmation phrase + agent-process refusal | `test_promotion_requires_human_and_phrase` |
| Production vs experimental separation | `model_registry/production.json` (human-written only) vs `artifacts/runs` / `artifacts/research_sandbox` | code structure |
| Protected versions | `delete_run` refuses protected runs | `test_registry_lifecycle` |
| Secrets stripped from experiment subprocesses | `sandbox_env()` keeps only PATH/HOME/locale/Python vars | `test_sandbox_env_strips_secrets` |

**Known residual risks.** These controls stop accidental or automated misuse within this code
base. They are not a security boundary against a malicious operator with shell access: the
approval check is a process-level guard, not cryptographic authentication. Loading checkpoints
uses `torch.load(weights_only=False)` because optimizer and RNG state require it. Only load
checkpoints produced by this pipeline (hash-verified); never load third-party `.pt` files with
this code.

**Automated scans:** `bandit -r src` reports 0 issues (6 justified `nosec` comments) and
`pip-audit -r requirements.txt` reports no known vulnerabilities (both run on 2026-12-25).
