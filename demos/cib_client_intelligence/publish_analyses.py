# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register the bank's curated client-intelligence measures as custom analyses.

Semantic compilation infers terms, joins and descriptions from the schema. The
measures below are business definitions it cannot infer on its own (what
"wallet share" or "supplier concentration" means at this bank), so they are
added as reviewed SQL through ``POST /api/custom-analyses``. The retriever
then surfaces them by meaning when a question needs them.

Run after the ``cib_client_intel`` connection has been ingested and compiled.

Usage::

    AUTO_ONTOLOGY_API_KEY=... uv run python demos/cib_client_intelligence/publish_analyses.py \\
        --base-url http://localhost:3000
"""

from __future__ import annotations

import argparse
import os

import httpx

# The demo data is a snapshot; "last 12 months" is measured back from it.
SNAPSHOT = "DATE '2026-06-30'"

ANALYSES: list[dict[str, str]] = [
    {
        "name": "Products held across the client group hierarchy",
        "description": (
            "Active products held by any legal entity of a client group, including indirect "
            "subsidiaries and controlled joint ventures, resolved through the ownership chain "
            "(analytics.group_entity_hierarchy) rather than the flat client_group_id."
        ),
        "sql": (
            "SELECT h.client_group_id, ph.product_code, count(*) AS holding_entities\n"
            "FROM analytics.group_entity_hierarchy h\n"
            "JOIN products.product_holding ph ON ph.legal_entity_id = h.legal_entity_id\n"
            "WHERE ph.end_date IS NULL\n"
            "GROUP BY h.client_group_id, ph.product_code"
        ),
    },
    {
        "name": "Wallet share by client group and product family",
        "description": (
            "Our revenue divided by the estimated total banking wallet of the client group, per "
            "product family and fiscal year. Ratio of totals; never average the ratios."
        ),
        "sql": (
            "SELECT client_group_id, fiscal_year, product_family,\n"
            "       sum(our_revenue_usd) / NULLIF(sum(estimated_wallet_usd), 0) AS wallet_share\n"
            "FROM wallet.wallet_estimate\n"
            "GROUP BY client_group_id, fiscal_year, product_family"
        ),
    },
    {
        "name": "Cross-currency payment share (last 12 months)",
        "description": (
            "Share of a client group's outbound payments through our accounts that were made in a "
            "currency other than the paying entity's functional (country) currency. A high share "
            "with no FX hedging held signals an FX hedging opportunity."
        ),
        "sql": (
            "SELECT h.client_group_id,\n"
            "       sum(f.amount_usd) FILTER (WHERE f.currency_code <> c.currency_code)\n"
            "         / NULLIF(sum(f.amount_usd), 0) AS cross_currency_share\n"
            "FROM payments.payment_flow_monthly f\n"
            "JOIN analytics.group_entity_hierarchy h ON h.legal_entity_id = f.legal_entity_id\n"
            "JOIN crm.legal_entity e ON e.legal_entity_id = f.legal_entity_id\n"
            "JOIN refdata.country c ON c.country_code = e.country_code\n"
            "WHERE f.direction = 'Outbound' AND f.flow_month > SNAPSHOT - INTERVAL '12 months'\n"
            "GROUP BY h.client_group_id"
        ),
    },
    {
        "name": "Supplier concentration (last 12 months)",
        "description": (
            "Share of a client group's supplier payments that go to identified named suppliers "
            "rather than the aggregated long tail. High concentration with no supply chain finance "
            "programme signals a supply chain finance opportunity."
        ),
        "sql": (
            "SELECT h.client_group_id,\n"
            "       sum(f.amount_usd) FILTER (WHERE f.counterparty_entity_id IS NOT NULL)\n"
            "         / NULLIF(sum(f.amount_usd), 0) AS named_supplier_share\n"
            "FROM payments.payment_flow_monthly f\n"
            "JOIN analytics.group_entity_hierarchy h ON h.legal_entity_id = f.legal_entity_id\n"
            "WHERE f.payment_purpose = 'Supplier' AND f.flow_month > SNAPSHOT - INTERVAL '12 months'\n"
            "GROUP BY h.client_group_id"
        ),
    },
    {
        "name": "Bonds maturing in the next 12 months",
        "description": (
            "Bonds issued by any entity of a client group (including finance vehicles) that mature "
            "within a year, with our role on the existing deal. A refinancing (DCM) opportunity."
        ),
        "sql": (
            "SELECT h.client_group_id, d.instrument_id, d.amount_usd, d.maturity_date, d.our_role\n"
            "FROM wallet.debt_instrument d\n"
            "JOIN analytics.group_entity_hierarchy h ON h.legal_entity_id = d.legal_entity_id\n"
            "WHERE d.instrument_type = 'Bond'\n"
            "  AND d.maturity_date BETWEEN SNAPSHOT AND SNAPSHOT + 365"
        ),
    },
    {
        "name": "Relationship edges between legal entities",
        "description": (
            "Every known link between two legal entities: ownership, material supplier payments, "
            "people who work or sat on boards at both, and deal counterparties. Use it to explain "
            "how a client and another company are connected, following several hops if needed."
        ),
        "sql": (
            "SELECT r.relationship_type, a.legal_name AS from_entity, b.legal_name AS to_entity, r.evidence\n"
            "FROM analytics.entity_relationship r\n"
            "JOIN crm.legal_entity a ON a.legal_entity_id = r.from_entity_id\n"
            "JOIN crm.legal_entity b ON b.legal_entity_id = r.to_entity_id"
        ),
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish curated CIB measures to Auto-Ontology."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("AUTO_ONTOLOGY_URL", "http://localhost:3000"),
    )
    parser.add_argument("--api-key", default=os.environ.get("AUTO_ONTOLOGY_API_KEY"))
    args = parser.parse_args()
    if not args.api_key:
        parser.error("set AUTO_ONTOLOGY_API_KEY or pass --api-key")

    headers = {"x-api-key": args.api_key}
    with httpx.Client(
        base_url=args.base_url.rstrip("/"), headers=headers, timeout=60
    ) as client:
        existing = client.get("/api/custom-analyses")  # no limit: every analysis
        existing.raise_for_status()
        have = {a.get("name") for a in existing.json().get("data", [])}
        for analysis in ANALYSES:
            if analysis["name"] in have:
                print(f"skip (exists): {analysis['name']}")
                continue
            body = {**analysis, "sql": analysis["sql"].replace("SNAPSHOT", SNAPSHOT)}
            resp = client.post("/api/custom-analyses", json=body)
            if resp.status_code >= 400:
                print(
                    f"FAILED {resp.status_code}: {analysis['name']}: {resp.text[:300]}"
                )
            else:
                print(f"added: {analysis['name']}")


if __name__ == "__main__":
    main()
