"""Experiment registry (SQLite). Records every run - successful or failed - with full lineage."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from novarq.errors import PolicyViolationError

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    run_name TEXT NOT NULL UNIQUE,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    parent_run TEXT,
    architecture TEXT NOT NULL,
    config_json TEXT NOT NULL,
    param_count INTEGER,
    dataset_version TEXT,
    dataset_manifest_sha256 TEXT,
    tokenizer_version TEXT,
    tokenizer_sha256 TEXT,
    seed INTEGER,
    train_steps INTEGER,
    train_tokens INTEGER,
    device TEXT,
    gpu_type TEXT,
    peak_memory_mb REAL,
    duration_s REAL,
    estimated_cost_inr REAL DEFAULT 0,
    train_loss REAL,
    val_loss REAL,
    val_perplexity REAL,
    memory_metrics_json TEXT,
    benchmark_json TEXT,
    status TEXT NOT NULL,
    failure TEXT,
    decision TEXT,
    origin TEXT NOT NULL DEFAULT 'manual',
    run_dir TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    run_name TEXT,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
"""

VALID_STATUS = ("running", "completed", "failed", "interrupted")
_UPDATABLE = {
    "status",
    "failure",
    "decision",
    "train_loss",
    "val_loss",
    "val_perplexity",
    "train_steps",
    "train_tokens",
    "duration_s",
    "peak_memory_mb",
    "memory_metrics_json",
    "benchmark_json",
    "estimated_cost_inr",
    "gpu_type",
    "device",
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ExperimentRegistry:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create_run(
        self,
        run_name: str,
        config: dict[str, Any],
        param_count: int,
        manifest: dict[str, Any] | None,
        manifest_sha256: str | None,
        tokenizer_meta: dict[str, Any] | None,
        run_dir: str,
        origin: str = "manual",
    ) -> str:
        model = config["model"]
        exp_id = f"exp-{uuid.uuid4().hex[:12]}"
        with self._conn() as c:
            existing = c.execute("SELECT experiment_id FROM experiments WHERE run_name=?", (run_name,)).fetchone()
            if existing is not None:
                c.execute("UPDATE experiments SET status='running', failure=NULL WHERE run_name=?", (run_name,))
                return str(existing["experiment_id"])
            c.execute(
                """INSERT INTO experiments (experiment_id, created_utc, run_name, model_id, model_version,
                parent_run, architecture, config_json, param_count, dataset_version,
                dataset_manifest_sha256, tokenizer_version, tokenizer_sha256, seed, status, origin, run_dir)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    exp_id,
                    _now(),
                    run_name,
                    model["model_name"],
                    model["model_version"],
                    config.get("parent_run"),
                    model["architecture"],
                    json.dumps(config, sort_keys=True),
                    param_count,
                    (manifest or {}).get("dataset_version"),
                    manifest_sha256,
                    (tokenizer_meta or {}).get("version"),
                    (tokenizer_meta or {}).get("tokenizer_sha256"),
                    config["train"]["seed"],
                    "running",
                    origin,
                    run_dir,
                ),
            )
        self.log_event(run_name, "run_created", {"experiment_id": exp_id, "origin": origin})
        return exp_id

    def update_run(self, run_name: str, **fields: Any) -> None:
        bad = set(fields) - _UPDATABLE
        if bad:
            raise ValueError(f"fields not updatable: {sorted(bad)}")
        if "status" in fields and fields["status"] not in VALID_STATUS:
            raise ValueError(f"invalid status {fields['status']}")
        for k in ("memory_metrics_json", "benchmark_json"):
            if k in fields and not isinstance(fields[k], str):
                fields[k] = json.dumps(fields[k], sort_keys=True)
        sets = ", ".join(f"{k}=?" for k in fields)  # keys validated against _UPDATABLE above
        with self._conn() as c:
            cur = c.execute(f"UPDATE experiments SET {sets} WHERE run_name=?", (*fields.values(), run_name))  # nosec B608
            if cur.rowcount != 1:
                raise KeyError(f"unknown run {run_name}")

    def log_event(self, run_name: str | None, kind: str, payload: dict[str, Any]) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO events (ts_utc, run_name, kind, payload_json) VALUES (?,?,?,?)",
                (_now(), run_name, kind, json.dumps(payload, sort_keys=True, default=str)),
            )

    # ------------------------------------------------------------------ queries
    def get(self, run_name: str) -> dict[str, Any]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM experiments WHERE run_name=?", (run_name,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_name}")
        return _decode(dict(row))

    def list_runs(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as c:
            if status is None:
                rows = c.execute("SELECT * FROM experiments ORDER BY created_utc, run_name").fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM experiments WHERE status=? ORDER BY created_utc, run_name", (status,)
                ).fetchall()
        return [_decode(dict(r)) for r in rows]

    def events(self, run_name: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as c:
            if run_name is None:
                rows = c.execute("SELECT * FROM events ORDER BY id").fetchall()
            else:
                rows = c.execute("SELECT * FROM events WHERE run_name=? ORDER BY id", (run_name,)).fetchall()
        return [dict(r) for r in rows]

    def lineage(self, run_name: str) -> list[str]:
        chain, cur = [], run_name
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            try:
                cur = self.get(cur)["parent_run"]
            except KeyError:
                break
        return chain

    def compare(
        self,
        run_names: list[str],
        keys: tuple[str, ...] = ("param_count", "val_loss", "val_perplexity", "train_tokens", "duration_s"),
    ) -> list[dict[str, Any]]:
        out = []
        for name in run_names:
            r = self.get(name)
            row = {"run_name": name, "architecture": r["architecture"], "status": r["status"]}
            row.update({k: r.get(k) for k in keys})
            row["memory_metrics"] = r.get("memory_metrics")
            out.append(row)
        return out

    def export(self, path: str | Path) -> None:
        data = {"exported_utc": _now(), "experiments": self.list_runs()}
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")

    def delete_run(self, run_name: str, protected_runs: set[str]) -> None:
        if run_name in protected_runs:
            raise PolicyViolationError(f"run {run_name} backs a protected model version and cannot be deleted")
        with self._conn() as c:
            c.execute("DELETE FROM experiments WHERE run_name=?", (run_name,))
        self.log_event(run_name, "run_deleted", {})


def _decode(row: dict[str, Any]) -> dict[str, Any]:
    row["config"] = json.loads(row.pop("config_json"))
    mm = row.pop("memory_metrics_json")
    bm = row.pop("benchmark_json")
    row["memory_metrics"] = json.loads(mm) if mm else None
    row["benchmarks"] = json.loads(bm) if bm else None
    return row
