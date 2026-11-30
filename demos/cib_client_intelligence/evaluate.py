# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask Auto-Ontology the demo questions and score its answers against gold SQL.

Each question in ``generated/questions.json`` maps to a row of the "which
technology answers which question" table (and, where relevant, to one of the
three lighthouse experiments). Gold answers are computed by running the gold
SQL directly against the demo database; Auto-Ontology's answer is fetched from
the public chat API (``POST /api/chat/completions``, server-sent events).

Usage::

    # Gold answers only (no Auto-Ontology needed)
    uv run python demos/cib_client_intelligence/evaluate.py --gold-only

    # Full run against a deployment
    AUTO_ONTOLOGY_API_KEY=... uv run python demos/cib_client_intelligence/evaluate.py \\
        --base-url http://localhost:3000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import psycopg

HERE = Path(__file__).resolve().parent
PRODUCT_WORDS = {
    "FX_HEDGE": ["fx hedg", "fx forward", "currency hedg", "fx_hedge"],
    "SCF": ["supply chain finance", "supplier finance", "scf"],
    "LIQ_POOL": ["cash pool", "liquidity management", "liq_pool"],
    "DCM_BOND": ["bond", "dcm", "debt capital market", "refinanc"],
    "MA_ADVISORY": ["m&a", "acquisition", "advisory", "ma_advisory"],
    "TRADE_FIN": ["trade finance", "letter of credit", "trade_fin"],
    "IRS": ["interest rate swap", "rate hedg", "irs"],
}


def gold_rows(dsn: str, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description or []]
        return cols, list(cur.fetchall())


def ask(base_url: str, api_key: str, question: str, timeout: float) -> dict[str, Any]:
    """One text-to-SQL turn through the public chat API."""
    answer: dict[str, Any] = {}
    with httpx.stream(
        "POST",
        f"{base_url.rstrip('/')}/api/chat/completions",
        json={"question": question},
        headers={"x-api-key": api_key, "Accept": "text/event-stream"},
        timeout=timeout,
    ) as resp:
        if resp.status_code != 200:
            resp.read()
            return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                answer = event.get("answer") or {}
            elif event.get("type") == "error":
                return {"error": event.get("message") or "agent error"}
    rows = answer.get("sql_response_from_db") or answer.get("result") or []
    if isinstance(rows, str):
        try:
            rows = json.loads(rows)
        except json.JSONDecodeError:
            rows = []
    return {
        "text": str(answer.get("response") or ""),
        "sql": str(answer.get("sql_code") or ""),
        "rows": rows,
    }


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _haystack(result: dict[str, Any]) -> str:
    return (
        _norm(result.get("text", ""))
        + " "
        + _norm(json.dumps(result.get("rows", []), default=str))
    )


def _numbers(text: str) -> list[float]:
    out = []
    for m in re.finditer(
        r"(\d[\d,]*\.?\d*)\s*(billion|bn|million|mn|m\b|k\b)?", text, re.I
    ):
        try:
            n = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        n *= {
            "billion": 1e9,
            "bn": 1e9,
            "million": 1e6,
            "mn": 1e6,
            "m": 1e6,
            "k": 1e3,
        }.get(unit, 1)
        out.append(n)
    return out


def score(
    q: dict[str, Any],
    cols: list[str],
    gold: list[tuple[Any, ...]],
    result: dict[str, Any],
) -> dict[str, Any]:
    if "error" in result:
        return {"verdict": "error", "detail": result["error"]}
    hay = _haystack(result)
    kind = q["answer_type"]
    check = q["check"]
    if kind == "out_of_scope":
        return {
            "verdict": "manual",
            "detail": "Expected: say it cannot answer from the data and point to document search.",
        }
    if kind == "scalar":
        target = float(gold[0][cols.index(check["column"])]) if gold else None
        if target is None:
            return {"verdict": "fail", "detail": "no gold value"}
        tol = abs(target) * check.get("tolerance_pct", 1) / 100
        hit = any(abs(n - target) <= tol for n in _numbers(hay))
        return {"verdict": "pass" if hit else "fail", "detail": f"gold {target:,.2f}"}
    if kind == "row":
        key = str(gold[0][cols.index(check["contains_any_column"])]) if gold else ""
        return {
            "verdict": "pass" if key.lower() in hay else "fail",
            "detail": f"gold {key}",
        }
    if kind == "set":
        values = {_norm(r[cols.index(check["key_column"])]) for r in gold}
        found = {v for v in values if v in hay}
        recall = len(found) / len(values) if values else 1.0
        verdict = "pass" if recall >= 0.8 else "partial" if recall > 0 else "fail"
        return {
            "verdict": verdict,
            "detail": f"recall {recall:.0%} of {len(values)} gold values",
        }
    if kind == "path":
        hit = [v for v in check["must_mention_any"] if _norm(v) in hay]
        return {
            "verdict": "pass" if hit else "fail",
            "detail": f"mentions {hit}"
            if hit
            else f"expected one of {check['must_mention_any']}",
        }
    if kind == "products":
        expected = check["expected_products"]
        found = [
            p
            for p in expected
            if any(w in hay for w in PRODUCT_WORDS.get(p, [p.lower()]))
        ]
        recall = len(found) / len(expected) if expected else 1.0
        verdict = "pass" if recall >= 0.6 else "partial" if found else "fail"
        return {"verdict": verdict, "detail": f"found {found} of {expected}"}
    return {"verdict": "manual", "detail": "unknown answer type"}


def to_jsonable(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    return [
        [
            float(v)
            if isinstance(v, Decimal)
            else (v.isoformat() if hasattr(v, "isoformat") else v)
            for v in r
        ]
        for r in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Auto-Ontology on the CIB demo questions."
    )
    parser.add_argument(
        "--dsn",
        default=os.environ.get(
            "CIB_DEMO_DSN", "postgresql://postgres@localhost:5432/cib_client_intel"
        ),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("AUTO_ONTOLOGY_URL", "http://localhost:3000"),
    )
    parser.add_argument("--api-key", default=os.environ.get("AUTO_ONTOLOGY_API_KEY"))
    parser.add_argument("--generated", type=Path, default=HERE / "generated")
    parser.add_argument("--only", help="Comma-separated question ids, e.g. Q04,Q06a")
    parser.add_argument(
        "--gold-only",
        action="store_true",
        help="Print gold answers; do not call Auto-Ontology",
    )
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    questions = json.loads((args.generated / "questions.json").read_text())
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if not args.gold_only and not args.api_key:
        parser.error("set AUTO_ONTOLOGY_API_KEY (or --api-key), or pass --gold-only")

    out_dir = args.generated / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for q in questions:
        cols, gold = gold_rows(args.dsn, q["gold_sql"]) if q["gold_sql"] else ([], [])
        rec: dict[str, Any] = {
            "id": q["id"],
            "question": q["question"],
            "best_technology": q["best_technology"],
            "experiment": q["experiment"],
            "gold_columns": cols,
            "gold_rows": to_jsonable(gold[:50]),
        }
        print(f"\n[{q['id']}] {q['question']}  ({q['best_technology']})")
        if gold:
            print(f"  gold: {len(gold)} row(s); first: {to_jsonable(gold[:1])[0]}")
        elif q["check"].get("expected_products"):
            print(f"  gold products: {q['check']['expected_products']}")
        elif q["check"].get("must_mention_any"):
            print(f"  gold path via: {q['check']['must_mention_any']}")
        if not args.gold_only:
            t0 = time.monotonic()
            result = ask(args.base_url, args.api_key, q["question"], args.timeout)
            rec["seconds"] = round(time.monotonic() - t0, 1)
            rec["auto_ontology"] = result
            rec["score"] = score(q, cols, gold, result)
            print(
                f"  auto-ontology: {rec['score']['verdict']} ({rec['score']['detail']}) in {rec['seconds']}s"
            )
        records.append(rec)

    (out_dir / "eval_results.json").write_text(
        json.dumps(records, indent=2, default=str) + "\n"
    )
    if not args.gold_only:
        lines = [
            "# Auto-Ontology on the CIB question set",
            "",
            "| Id | Question | Best technology | Verdict | Detail |",
            "|---|---|---|---|---|",
        ]
        for r in records:
            s = r["score"]
            lines.append(
                f"| {r['id']} | {r['question']} | {r['best_technology']} | {s['verdict']} | {s['detail']} |"
            )
        (out_dir / "eval_report.md").write_text("\n".join(lines) + "\n")
        print(f"\nReport: {out_dir / 'eval_report.md'}")


if __name__ == "__main__":
    main()
