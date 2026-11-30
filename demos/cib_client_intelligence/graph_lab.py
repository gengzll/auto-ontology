# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the three lighthouse experiments against the loaded demo database.

This is the *graph + analytics* side of the hypothesis, made deliberately
transparent: plain Python over the rows in Postgres, no model calls. Each
experiment is scored against ``generated/ground_truth.json`` next to one or
more "today" baselines that look at a single silo.

* Experiment 1 - cross-sell / next best action
    baseline A  current pipeline (what bankers already logged)
    baseline B  silo product-gap model (peer penetration at the parent entity)
    graph       signals joined across hierarchy, payments, debt, wallet, events
    graph+text  the same, plus intent read from call reports. A keyword stub
                stands in for the LLM extraction step here.
* Experiment 2 - event -> opportunity
    baseline    the static playbook for the event type
    graph       playbook filtered by point-in-time context (what the group
                held, where it operated, its rating, ... on the event date)
* Experiment 3 - relationship intelligence
    baseline    direct (1-hop) relationships of the parent entity
    graph       shortest path over ownership, payments, people and deals

Usage::

    uv run python demos/cib_client_intelligence/graph_lab.py \\
        --dsn postgresql://postgres:<password>@localhost:5432/cib_client_intel
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

HERE = Path(__file__).resolve().parent
OPEN_STAGES = ("Identified", "Qualified", "Proposal")

# Stand-in for an LLM that reads call reports and returns (product, intent).
# Kept tiny and visible on purpose; in the demo story this is where the LLM sits.
TEXT_CUES: dict[str, dict[str, list[str]]] = {
    "FX_HEDGE": {
        "positive": ["fx volatility", "hedging programme"],
        "negative": ["prohibits derivatives", "natural hedge"],
    },
    "SCF": {
        "positive": ["extend payment terms", "supplier finance programme"],
        "negative": ["rejected for accounting", "not a priority"],
    },
    "DCM_BOND": {
        "positive": ["green bond", "dcm update"],
        "negative": ["no refinancing needed"],
    },
    "MA_ADVISORY": {
        "positive": ["acquisition targets"],
        "negative": ["no acquisition plans"],
    },
}


def load(conn: psycopg.Connection, sql: str, *params: Any) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params or None)
        return list(cur.fetchall())


def prf(predicted: set[Any], actual: set[Any]) -> dict[str, float | int]:
    tp = len(predicted & actual)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(actual) if actual else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "predicted": len(predicted),
        "true_positives": tp,
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
    }


class Lab:
    def __init__(self, conn: psycopg.Connection, truth: dict[str, Any]) -> None:
        self.conn = conn
        self.truth = truth
        self.as_of = date.fromisoformat(truth["as_of_date"])
        self._load()

    # -- data ----------------------------------------------------------------

    def _load(self) -> None:
        c = self.conn
        self.ccy = {
            r["country_code"]: r["currency_code"]
            for r in load(c, "SELECT * FROM refdata.country")
        }
        self.emerging = {
            r["country_code"]
            for r in load(c, "SELECT * FROM refdata.country WHERE is_emerging_market")
        }
        self.product_family = {
            r["product_code"]: r["product_family"]
            for r in load(c, "SELECT * FROM refdata.product")
        }
        self.groups = {
            r["client_group_id"]: r for r in load(c, "SELECT * FROM crm.client_group")
        }
        self.entities = {
            r["legal_entity_id"]: r for r in load(c, "SELECT * FROM crm.legal_entity")
        }
        self.hierarchy: dict[str, set[str]] = defaultdict(set)
        for r in load(c, "SELECT * FROM analytics.group_entity_hierarchy"):
            self.hierarchy[r["client_group_id"]].add(r["legal_entity_id"])
        self.holdings = load(c, "SELECT * FROM products.product_holding")
        self.flows = load(
            c,
            "SELECT legal_entity_id, counterparty_entity_id, direction, payment_purpose, "
            "currency_code, amount_usd::float AS amount FROM payments.payment_flow_monthly "
            "WHERE flow_month > %s",
            self.as_of - timedelta(days=366),
        )
        self.debt = load(
            c, "SELECT *, amount_usd::float AS amount FROM wallet.debt_instrument"
        )
        self.wallet = load(c, "SELECT * FROM wallet.wallet_estimate")
        self.financials = load(
            c, "SELECT *, revenue_usd::float AS revenue FROM wallet.client_financials"
        )
        self.events = load(
            c, "SELECT *, amount_usd::float AS amount FROM events.corporate_event"
        )
        self.opps = load(c, "SELECT * FROM pipeline.opportunity")
        self.call_reports = load(c, "SELECT * FROM crm.call_report")
        self.ownership = load(
            c, "SELECT * FROM crm.entity_ownership WHERE end_date IS NULL"
        )
        self.roles = load(
            c,
            "SELECT r.*, c.full_name FROM crm.contact_role r JOIN crm.contact c USING (contact_id)",
        )
        self.deals = load(c, "SELECT * FROM deals.deal")
        self.deal_parties = load(c, "SELECT * FROM deals.deal_party")

    def group_of_entity(self, eid: str) -> str | None:
        for gid, ents in self.hierarchy.items():
            if eid in ents:
                return gid
        return None

    def held(self, gid: str, when: date, entities: set[str] | None = None) -> set[str]:
        ents = entities if entities is not None else self.hierarchy[gid]
        return {
            h["product_code"]
            for h in self.holdings
            if h["legal_entity_id"] in ents
            and h["start_date"] <= when
            and (h["end_date"] is None or h["end_date"] > when)
        }

    def revenue(self, gid: str, fiscal_year: int) -> float:
        up = self.groups[gid]["ultimate_parent_entity_id"]
        rows = [
            f
            for f in self.financials
            if f["legal_entity_id"] == up and f["fiscal_year"] <= fiscal_year
        ]
        return max(rows, key=lambda f: f["fiscal_year"])["revenue"] if rows else 0.0

    # -- experiment 1 ----------------------------------------------------------

    def baseline_pipeline(self, focus: list[str]) -> set[tuple[str, str]]:
        return {
            (o["client_group_id"], o["product_code"])
            for o in self.opps
            if o["client_group_id"] in focus and o["stage"] in OPEN_STAGES
        }

    def baseline_product_gap(
        self, focus: list[str], top_k: int = 3
    ) -> set[tuple[str, str]]:
        """Peer penetration at the parent entity only - one silo, one level."""
        by_industry: dict[str, list[str]] = defaultdict(list)
        for gid, g in self.groups.items():
            by_industry[g["industry_code"]].append(gid)
        out: set[tuple[str, str]] = set()
        for gid in focus:
            g = self.groups[gid]
            peers = [p for p in by_industry[g["industry_code"]] if p != gid] or list(
                self.groups
            )
            peer_held = [
                self.held(p, self.as_of, {self.groups[p]["ultimate_parent_entity_id"]})
                for p in peers
            ]
            mine = self.held(gid, self.as_of, {g["ultimate_parent_entity_id"]})
            penetration = {
                prod: sum(prod in h for h in peer_held) / len(peer_held)
                for prod in self.product_family
            }
            ranked = sorted(
                (p for p in penetration if p not in mine and penetration[p] > 0),
                key=lambda p: -penetration[p],
            )
            out |= {(gid, p) for p in ranked[:top_k]}
        return out

    def graph_signals(self, gid: str, use_text: bool) -> dict[str, list[str]]:
        """Return {product: [evidence, ...]} for every recommended product."""
        ents = self.hierarchy[gid]
        held = self.held(gid, self.as_of)
        recs: dict[str, list[str]] = {}

        out_flows = [
            f
            for f in self.flows
            if f["legal_entity_id"] in ents and f["direction"] == "Outbound"
        ]
        total_out = sum(f["amount"] for f in out_flows) or 1.0
        cross = sum(
            f["amount"]
            for f in out_flows
            if f["currency_code"]
            != self.ccy[self.entities[f["legal_entity_id"]]["country_code"]]
        )
        supplier = [f for f in out_flows if f["payment_purpose"] == "Supplier"]
        supplier_total = sum(f["amount"] for f in supplier) or 1.0
        named_supplier = sum(
            f["amount"] for f in supplier if f["counterparty_entity_id"]
        )
        interco = sum(
            f["amount"] for f in out_flows if f["payment_purpose"] == "Intercompany"
        )
        footprint = {self.entities[e]["country_code"] for e in ents}

        text = self._text_intent(gid) if use_text else {}

        def add(product: str, evidence: list[str]) -> None:
            if product in held:
                return
            if text.get(product) == "negative":
                return
            recs[product] = evidence

        cross_share = cross / total_out
        if cross_share >= 0.15 or text.get("FX_HEDGE") == "positive":
            add(
                "FX_HEDGE",
                [
                    f"{cross_share:.0%} of outbound payments are in a non-functional currency",
                    "no FX hedging held anywhere in the group",
                ],
            )
        conc = named_supplier / supplier_total
        if conc >= 0.3 or text.get("SCF") == "positive":
            add(
                "SCF",
                [
                    f"top named suppliers take {conc:.0%} of supplier spend",
                    "no supply chain finance programme",
                ],
            )
        if len(footprint) >= 4 and interco / total_out >= 0.1:
            add(
                "LIQ_POOL",
                [
                    f"operates in {len(footprint)} countries",
                    f"intercompany flows are {interco / total_out:.0%} of outbound",
                    "no cash pool",
                ],
            )

        cm = [
            w
            for w in self.wallet
            if w["client_group_id"] == gid
            and w["fiscal_year"] == 2025
            and w["product_family"] == "Capital Markets"
        ]
        cm_share = (
            (float(cm[0]["our_revenue_usd"]) / float(cm[0]["estimated_wallet_usd"]))
            if cm
            else 1.0
        )
        maturing = [
            d
            for d in self.debt
            if d["legal_entity_id"] in ents
            and d["instrument_type"] == "Bond"
            and self.as_of < d["maturity_date"] <= self.as_of + timedelta(days=365)
            and d["our_role"] != "Bookrunner"
        ]
        if (maturing and cm_share < 0.10) or text.get("DCM_BOND") == "positive":
            ev = (
                [
                    f"bond of USD {maturing[0]['amount'] / 1e6:,.0f}m matures {maturing[0]['maturity_date']}"
                ]
                if maturing
                else []
            )
            add(
                "DCM_BOND", [*ev, f"our Capital Markets wallet share is {cm_share:.0%}"]
            )

        recent_review = [
            e
            for e in self.events
            if e["legal_entity_id"] in ents
            and e["event_type"] == "STRATEGIC_REVIEW"
            and e["event_date"] > self.as_of - timedelta(days=180)
        ]
        mandated = any(
            o["client_group_id"] == gid
            and o["product_code"] == "MA_ADVISORY"
            and o["stage"] == "Mandated"
            for o in self.opps
        )
        if (recent_review or text.get("MA_ADVISORY") == "positive") and not mandated:
            add(
                "MA_ADVISORY",
                [e["headline"] for e in recent_review]
                or ["M&A intent in call reports"],
            )

        new_em = [
            e
            for e in ents
            if self.entities[e]["country_code"] in self.emerging
            and self.entities[e]["incorporation_date"]
            and self.entities[e]["incorporation_date"]
            > self.as_of - timedelta(days=365)
        ]
        if new_em:
            add(
                "TRADE_FIN",
                [f"new subsidiary {self.entities[e]['legal_name']}" for e in new_em]
                + ["no trade finance line"],
            )

        floating = [
            d
            for d in self.debt
            if d["legal_entity_id"] in ents
            and d["rate_type"] == "Floating"
            and d["amount"] >= 5e8
            and d["maturity_date"] > self.as_of + timedelta(days=730)
        ]
        if floating:
            add(
                "IRS",
                [
                    f"USD {floating[0]['amount'] / 1e6:,.0f}m floating-rate term loan to {floating[0]['maturity_date']}",
                    "no interest rate swap",
                ],
            )
        return recs

    def _text_intent(self, gid: str) -> dict[str, str]:
        intent: dict[str, str] = {}
        for cr in sorted(
            (c for c in self.call_reports if c["client_group_id"] == gid),
            key=lambda c: c["meeting_date"],
        ):
            if cr["meeting_date"] < self.as_of - timedelta(days=180):
                continue
            notes = cr["notes"].lower()
            for product, cues in TEXT_CUES.items():
                if any(k in notes for k in cues["negative"]):
                    intent[product] = "negative"
                elif any(k in notes for k in cues["positive"]):
                    intent[product] = "positive"
        return intent

    def experiment_1(self, out_dir: Path) -> dict[str, Any]:
        t = self.truth["experiment_1_cross_sell"]
        focus = t["focus_client_groups"]
        actual = {(n["client_group_id"], n["product_code"]) for n in t["true_needs"]}
        observable = {
            (n["client_group_id"], n["product_code"])
            for n in t["true_needs"]
            if n["state"] != "latent"
        }
        graph: dict[tuple[str, str], list[str]] = {}
        graph_text: dict[tuple[str, str], list[str]] = {}
        for gid in focus:
            for p, ev in self.graph_signals(gid, use_text=False).items():
                graph[(gid, p)] = ev
            for p, ev in self.graph_signals(gid, use_text=True).items():
                graph_text[(gid, p)] = ev
        methods = {
            "A. current pipeline": self.baseline_pipeline(focus),
            "B. silo product-gap model": self.baseline_product_gap(focus),
            "C. graph (structured signals)": set(graph),
            "D. graph + call-report intent": set(graph_text),
        }
        results = {name: prf(pred, actual) for name, pred in methods.items()}
        with (out_dir / "exp1_recommendations.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "client_group_id",
                    "group_name",
                    "product_code",
                    "in_current_pipeline",
                    "evidence",
                    "is_true_need",
                ]
            )
            pipeline = methods["A. current pipeline"]
            for (gid, p), ev in sorted(graph_text.items()):
                w.writerow(
                    [
                        gid,
                        self.groups[gid]["group_name"],
                        p,
                        (gid, p) in pipeline,
                        " | ".join(ev),
                        (gid, p) in actual,
                    ]
                )
        with (out_dir / "banker_feedback_template.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "client_group",
                    "recommended_product",
                    "evidence",
                    "banker_accepts (Y/N)",
                    "already_known (Y/N)",
                    "comment",
                ]
            )
            for (gid, p), ev in sorted(graph_text.items()):
                w.writerow(
                    [self.groups[gid]["group_name"], p, " | ".join(ev), "", "", ""]
                )
        return {
            "true_needs": len(actual),
            "observable_true_needs": len(observable),
            "methods": results,
            "new_vs_pipeline": len(
                set(graph_text) & actual - methods["A. current pipeline"]
            ),
        }

    # -- experiment 2 ----------------------------------------------------------

    def graph_event_products(self, ev: dict[str, Any], gid: str) -> set[str]:
        """Point-in-time: only data dated on or before the event."""
        when = ev["event_date"]
        held = self.held(gid, when)
        ents = self.hierarchy[gid]
        footprint = {
            self.entities[e]["country_code"]
            for e in ents
            if (self.entities[e]["incorporation_date"] or date.min) <= when
        }
        hq_ccy = self.ccy[self.groups[gid]["hq_country_code"]]
        rev = self.revenue(gid, when.year - 1) or 1.0
        rating = next(
            (
                f["credit_rating"]
                for f in self.financials
                if f["legal_entity_id"] == self.groups[gid]["ultimate_parent_entity_id"]
            ),
            "BBB",
        )
        etype = ev["event_type"]
        country = ev["country_code"]
        amount = ev["amount"] or 0.0
        out: set[str] = set()
        if etype == "ACQUISITION_ANNOUNCED":
            out.add("MA_ADVISORY")
            if amount >= 0.12 * rev:
                out.add("ACQ_FIN")
            if country and self.ccy[country] != hq_ccy and "FX_HEDGE" not in held:
                out.add("FX_HEDGE")
            if country and country not in footprint:
                out.add("CASH_MGMT")
                if "TRADE_FIN" not in held:
                    out.add("TRADE_FIN")
        elif etype == "NEW_MARKET_ENTRY":
            out.add("CASH_MGMT")
            if "TRADE_FIN" not in held:
                out.add("TRADE_FIN")
            if country and self.ccy[country] != hq_ccy and "FX_HEDGE" not in held:
                out.add("FX_HEDGE")
        elif etype == "BOND_MATURITY_ANNOUNCED":
            out.add(
                "SYND_LOAN"
                if rating.startswith("BB") and not rating.startswith("BBB")
                else "DCM_BOND"
            )
            if "IRS" not in held:
                out.add("IRS")
        elif etype == "CREDIT_RATING_DOWNGRADE":
            out |= {"RCF", "SYND_LOAN"}
        elif etype == "DIVESTITURE":
            out.add("MA_ADVISORY")
            if len(footprint) >= 3 and "LIQ_POOL" not in held:
                out.add("LIQ_POOL")
        elif etype == "CAPEX_PROGRAM":
            out.add("SYND_LOAN")
            if (
                self.groups[gid]["industry_code"]
                in ("METL", "ENER", "CHEM", "AUTO", "FOOD")
                and "COMMOD_HEDGE" not in held
            ):
                out.add("COMMOD_HEDGE")
            if "IRS" not in held:
                out.add("IRS")
        elif etype == "SUBSIDIARY_IPO_PLANNED":
            out.add("ECM")
        return out

    def experiment_2(self, out_dir: Path) -> dict[str, Any]:
        t = self.truth["experiment_2_event_to_opportunity"]
        events = {e["event_id"]: e for e in self.events}
        actual: set[tuple[str, str]] = set()
        playbook: set[tuple[str, str]] = set()
        graph: set[tuple[str, str]] = set()
        rows = []
        for item in t["events"]:
            ev = events[item["event_id"]]
            gid = item["client_group_id"]
            actual |= {(item["event_id"], p) for p in item["materialised_products"]}
            playbook |= {(item["event_id"], p) for p in item["playbook_products"]}
            g_pred = self.graph_event_products(ev, gid)
            graph |= {(item["event_id"], p) for p in g_pred}
            rows.append(
                [
                    item["event_id"],
                    self.groups[gid]["group_name"],
                    item["event_type"],
                    item["event_date"],
                    ";".join(sorted(g_pred)),
                    ";".join(item["materialised_products"]),
                ]
            )
        with (out_dir / "exp2_event_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                [
                    "event_id",
                    "group_name",
                    "event_type",
                    "event_date",
                    "graph_predicted",
                    "actually_transacted",
                ]
            )
            w.writerows(rows)
        won = {
            (d["client_group_id"], d["product_code"])
            for d in self.deals
            if d["outcome"] == "Executed"
        }
        return {
            "events": len(t["events"]),
            "materialised_opportunities": len(actual),
            "methods": {
                "A. static event playbook": prf(playbook, actual),
                "B. graph context (point-in-time)": prf(graph, actual),
            },
            "executed_deals_in_db": len(won),
        }

    # -- experiment 3 ----------------------------------------------------------

    def _edge_graph(self) -> dict[str, list[tuple[str, str]]]:
        adj: dict[str, list[tuple[str, str]]] = defaultdict(list)

        def link(a: str, b: str, label: str, directed: bool = False) -> None:
            adj[a].append((b, label))
            if not directed:
                adj[b].append((a, label))

        for o in self.ownership:
            link(
                o["owner_entity_id"],
                o["owned_entity_id"],
                f"owns {o['ownership_pct']}%",
            )
        totals: dict[tuple[str, str], float] = defaultdict(float)
        for f in self.flows:
            if f["counterparty_entity_id"] and f["payment_purpose"] == "Supplier":
                totals[(f["legal_entity_id"], f["counterparty_entity_id"])] += f[
                    "amount"
                ]
        for (a, b), amt in totals.items():
            if amt >= 5e6:
                # Directed: "A pays S" and "B pays S" does not make A and B related,
                # so the search may follow a payment only from payer to supplier.
                link(a, b, f"pays supplier USD {amt / 1e6:,.0f}m/yr", directed=True)
        for r in self.roles:
            link(
                f"person:{r['full_name']}",
                r["legal_entity_id"],
                r["job_title"] + (" (former)" if r["end_date"] else ""),
            )
        for p in self.deal_parties:
            d = next(d for d in self.deals if d["deal_id"] == p["deal_id"])
            link(
                d["legal_entity_id"],
                p["legal_entity_id"],
                f"deal: {d['deal_name']} ({p['party_role']})",
            )
        return adj

    def _name(self, node: str) -> str:
        return (
            node.removeprefix("person:")
            if node.startswith("person:")
            else self.entities[node]["legal_name"]
        )

    def shortest_path(
        self,
        adj: dict[str, list[tuple[str, str]]],
        start: str,
        goal: str,
        max_hops: int = 6,
    ) -> list[tuple[str, str]] | None:
        prev: dict[str, tuple[str, str] | None] = {start: None}
        queue = deque([(start, 0)])
        while queue:
            node, d = queue.popleft()
            if node == goal:
                path: list[tuple[str, str]] = []
                while prev[node] is not None:
                    parent, label = prev[node]  # type: ignore[misc]
                    path.append((label, node))
                    node = parent
                return list(reversed(path))
            if d >= max_hops:
                continue
            for nxt, label in adj[node]:
                if nxt not in prev:
                    prev[nxt] = (node, label)
                    queue.append((nxt, d + 1))
        return None

    def experiment_3(self, out_dir: Path) -> dict[str, Any]:
        t = self.truth["experiment_3_relationship_intelligence"]
        adj = self._edge_graph()
        results = []
        found_graph = found_flat = 0
        for c in t["connections"]:
            up = self.groups[c["client_group_id"]]["ultimate_parent_entity_id"]
            target = c["company_entity_id"]
            flat = any(
                n == target for n, _ in adj[up]
            )  # direct relationship of the parent only
            path = self.shortest_path(adj, up, target)
            names = [self._name(n) for _, n in path] if path else []
            hit = (
                bool(path)
                and any(v in names for v in c["via_names"])
                or (flat and c["connection_type"] == "deal_counterparty")
            )
            found_graph += hit
            found_flat += flat
            results.append(
                {
                    "client_group": c["client_group_name"],
                    "company": c["company_name"],
                    "planted": c["summary"],
                    "hops": len(path) if path else None,
                    "graph_path": " -> ".join(
                        [self.entities[up]["legal_name"]]
                        + [f"[{lbl}] {self._name(n)}" for lbl, n in path]
                    )
                    if path
                    else None,
                    "graph_found_planted_link": hit,
                    "direct_lookup_found": flat,
                }
            )
        (out_dir / "exp3_paths.json").write_text(json.dumps(results, indent=2) + "\n")
        hops = [r["hops"] for r in results if r["hops"]]
        return {
            "pairs": len(results),
            "methods": {
                "A. direct relationships of the parent entity": {"found": found_flat},
                "B. graph shortest path": {"found": found_graph},
            },
            "avg_hops": round(sum(hops) / len(hops), 2) if hops else None,
        }


def render(summary: dict[str, Any]) -> str:
    lines = ["# CIB Client Intelligence - experiment results (synthetic data)", ""]
    e1 = summary["experiment_1"]
    lines += [
        "## 1. Cross-sell / Next Best Action",
        f"{e1['true_needs']} true needs across 25 focus client groups "
        f"({e1['observable_true_needs']} have any observable signal).",
        "",
        "| Method | Recommended | Correct | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in e1["methods"].items():
        lines.append(
            f"| {name} | {m['predicted']} | {m['true_positives']} | {m['precision']:.0%} | {m['recall']:.0%} | {m['f1']:.2f} |"
        )
    lines += [
        "",
        f"True needs found by graph+text that are not already in the pipeline: **{e1['new_vs_pipeline']}**",
        "",
    ]
    e2 = summary["experiment_2"]
    lines += [
        "## 2. Event -> Opportunity",
        f"{e2['events']} historical events, {e2['materialised_opportunities']} (event, product) opportunities actually transacted.",
        "",
        "| Method | Predicted | Correct | Precision | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in e2["methods"].items():
        lines.append(
            f"| {name} | {m['predicted']} | {m['true_positives']} | {m['precision']:.0%} | {m['recall']:.0%} |"
        )
    e3 = summary["experiment_3"]
    lines += [
        "",
        "## 3. Relationship Intelligence",
        f"{e3['pairs']} planted Client A <-> Company B connections; average path length {e3['avg_hops']} hops.",
        "",
        "| Method | Connections found |",
        "|---|---:|",
    ]
    for name, m in e3["methods"].items():
        lines.append(f"| {name} | {m['found']} / {e3['pairs']} |")
    lines += [
        "",
        "> Synthetic data: the signals were planted by `generate.py`, so these numbers show the",
        "> mechanics and the shape of the comparison, not the size of the lift on real data.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the three lighthouse experiments."
    )
    parser.add_argument(
        "--dsn",
        default=os.environ.get(
            "CIB_DEMO_DSN", "postgresql://postgres@localhost:5432/cib_client_intel"
        ),
    )
    parser.add_argument("--generated", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    truth = json.loads((args.generated / "ground_truth.json").read_text())
    out_dir = args.generated / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(args.dsn) as conn:
        lab = Lab(conn, truth)
        summary = {
            "experiment_1": lab.experiment_1(out_dir),
            "experiment_2": lab.experiment_2(out_dir),
            "experiment_3": lab.experiment_3(out_dir),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = render(summary)
    (out_dir / "summary.md").write_text(report)
    print(report)
    print(f"Detail files written to {out_dir}")


if __name__ == "__main__":
    main()
