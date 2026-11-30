# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the synthetic CIB client-intelligence database and its answer keys.

Everything here is fictional. Company, person and bank names are assembled from
word lists; any resemblance to a real organisation is accidental.

The database is split into schemas that mirror the silos a corporate and
investment bank keeps today (CRM, payments, product holdings, wallet,
pipeline, deals, corporate events). The point of the demo is that the
interesting answers need several of them at once.

Signals are *planted* so the three lighthouse experiments have an answer key:

* Experiment 1 (cross-sell / next best action): every client group gets a
  hidden state per need (``need``, ``held``, ``decoy_sub`` ...) and the data in
  each silo is generated from that state. The answer key lists the true needs.
* Experiment 2 (event -> opportunity): historical corporate events, and the
  GB / TB / Markets deals that did or did not follow them.
* Experiment 3 (relationship intelligence): complex groups with deep
  hierarchies, plus planted multi-hop connections to other companies.

Output (default ``demos/cib_client_intelligence/generated/``):

* ``cib_client_intel.sql`` - DDL + data, loadable with ``psql -f`` or ``seed.py``
* ``ground_truth.json``     - answer keys for the three experiments
* ``questions.json``        - the evaluation question set with gold SQL

Usage::

    uv run python demos/cib_client_intelligence/generate.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SEED = 20261130
AS_OF = date(2026, 6, 30)
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

COUNTRIES: list[tuple[str, str, str, str, bool]] = [
    # code, name, region, currency, emerging market
    ("US", "United States", "Americas", "USD", False),
    ("CA", "Canada", "Americas", "CAD", False),
    ("MX", "Mexico", "Americas", "MXN", True),
    ("BR", "Brazil", "Americas", "BRL", True),
    ("GB", "United Kingdom", "EMEA", "GBP", False),
    ("DE", "Germany", "EMEA", "EUR", False),
    ("FR", "France", "EMEA", "EUR", False),
    ("NL", "Netherlands", "EMEA", "EUR", False),
    ("IE", "Ireland", "EMEA", "EUR", False),
    ("LU", "Luxembourg", "EMEA", "EUR", False),
    ("PL", "Poland", "EMEA", "PLN", True),
    ("AE", "United Arab Emirates", "EMEA", "AED", True),
    ("ZA", "South Africa", "EMEA", "ZAR", True),
    ("SG", "Singapore", "APAC", "SGD", False),
    ("HK", "Hong Kong SAR", "APAC", "HKD", False),
    ("CN", "China", "APAC", "CNY", True),
    ("JP", "Japan", "APAC", "JPY", False),
    ("IN", "India", "APAC", "INR", True),
    ("VN", "Vietnam", "APAC", "VND", True),
    ("AU", "Australia", "APAC", "AUD", False),
]
CCY = {c[0]: c[3] for c in COUNTRIES}
REGION = {c[0]: c[2] for c in COUNTRIES}
EMERGING = [c[0] for c in COUNTRIES if c[4]]
HQ_COUNTRIES = ["US", "GB", "DE", "FR", "NL", "SG", "JP", "AU", "CA", "HK"]
REGIONAL_HUBS = {"Americas": "US", "EMEA": "NL", "APAC": "SG"}
REGION_OPCOS = {
    "Americas": ["US", "CA", "MX", "BR"],
    "EMEA": ["GB", "DE", "FR", "PL", "AE", "ZA"],
    "APAC": ["SG", "CN", "JP", "IN", "VN", "AU", "HK"],
}

LEGAL_SUFFIX = {
    "US": "Inc.",
    "CA": "Inc.",
    "MX": "S.A. de C.V.",
    "BR": "Ltda.",
    "GB": "Ltd",
    "DE": "GmbH",
    "FR": "SAS",
    "NL": "B.V.",
    "IE": "DAC",
    "LU": "S.a r.l.",
    "PL": "Sp. z o.o.",
    "AE": "LLC",
    "ZA": "(Pty) Ltd",
    "SG": "Pte. Ltd.",
    "HK": "Limited",
    "CN": "Co., Ltd.",
    "JP": "K.K.",
    "IN": "Private Limited",
    "VN": "Co., Ltd.",
    "AU": "Pty Ltd",
}
PARENT_SUFFIX = {
    "US": "Corporation",
    "GB": "Group plc",
    "DE": "AG",
    "FR": "SA",
    "NL": "N.V.",
    "SG": "Holdings Ltd",
    "JP": "Corporation",
    "AU": "Limited",
    "CA": "Corp.",
    "HK": "Holdings Limited",
}

INDUSTRIES: list[tuple[str, str, str, list[str]]] = [
    (
        "AUTO",
        "Automotive & Components",
        "Industrials",
        ["Motors", "Automotive", "Mobility"],
    ),
    ("CHEM", "Chemicals", "Materials", ["Chemicals", "Polymers", "Materials"]),
    ("CONS", "Consumer Goods", "Consumer", ["Brands", "Consumer", "Home Products"]),
    ("ENER", "Energy & Utilities", "Energy", ["Energy", "Power", "Renewables"]),
    (
        "HLTH",
        "Healthcare & Pharma",
        "Healthcare",
        ["Pharma", "Life Sciences", "Medical"],
    ),
    (
        "INDU",
        "Industrial Machinery",
        "Industrials",
        ["Industries", "Engineering", "Machinery"],
    ),
    (
        "LOGI",
        "Transport & Logistics",
        "Industrials",
        ["Logistics", "Shipping", "Freight"],
    ),
    ("RETL", "Retail", "Consumer", ["Retail", "Stores", "Commerce"]),
    (
        "TECH",
        "Technology Hardware",
        "Technology",
        ["Technologies", "Electronics", "Systems"],
    ),
    ("FOOD", "Food & Agribusiness", "Consumer", ["Foods", "Agri", "Nutrition"]),
    ("METL", "Metals & Mining", "Materials", ["Metals", "Mining", "Resources"]),
]
IND_WORDS = {i[0]: i[3] for i in INDUSTRIES}

PRODUCTS: list[tuple[str, str, str, str]] = [
    # code, name, business line, wallet product family
    ("MA_ADVISORY", "M&A Advisory", "GB", "Advisory"),
    ("ACQ_FIN", "Acquisition Finance", "GB", "Lending"),
    ("DCM_BOND", "Bond Issuance (DCM)", "GB", "Capital Markets"),
    ("ECM", "Equity Capital Markets", "GB", "Capital Markets"),
    ("SYND_LOAN", "Syndicated Term Loan", "GB", "Lending"),
    ("RCF", "Revolving Credit Facility", "GB", "Lending"),
    ("CASH_MGMT", "Cash Management / Operating Accounts", "TB", "Cash"),
    ("LIQ_POOL", "Liquidity Management & Cash Pooling", "TB", "Cash"),
    ("PAYABLES", "Cross-border Payables (Host-to-Host)", "TB", "Cash"),
    ("TRADE_FIN", "Trade Finance (LCs & Guarantees)", "TB", "Trade"),
    ("SCF", "Supply Chain Finance", "TB", "Trade"),
    ("FX_SPOT", "FX Spot", "Markets", "FX"),
    ("FX_HEDGE", "FX Forwards & Options Hedging", "Markets", "FX"),
    ("IRS", "Interest Rate Swaps", "Markets", "Rates"),
    ("COMMOD_HEDGE", "Commodity Hedging", "Markets", "Commodities"),
]
PRODUCT_FAMILY = {p[0]: p[3] for p in PRODUCTS}
PRODUCT_NAME = {p[0]: p[1] for p in PRODUCTS}
PRODUCT_LINE = {p[0]: p[2] for p in PRODUCTS}
FAMILIES = sorted({p[3] for p in PRODUCTS})
ONGOING_PRODUCTS = [
    "RCF",
    "SYND_LOAN",
    "CASH_MGMT",
    "LIQ_POOL",
    "PAYABLES",
    "TRADE_FIN",
    "SCF",
    "FX_SPOT",
    "FX_HEDGE",
    "IRS",
    "COMMOD_HEDGE",
]

# The seven needs planted for experiment 1, each tied to the product it sells.
NEEDS = ["FX_HEDGE", "SCF", "LIQ_POOL", "DCM_BOND", "MA_ADVISORY", "TRADE_FIN", "IRS"]

NAME_STEMS = (
    "Aurelia Brightwater Caldera Driftwood Everhart Fennmoor Galloway Halvorsen "
    "Ironbridge Juniper Kestrel Lumen Marlowe Northgate Oakhurst Pemberton Quillon "
    "Redfern Silverline Thornbury Umberfield Valemont Westbrook Yarrow Zephyr "
    "Ashcombe Blackmoor Corrigan Dunmore Elmstead Foxley Greyhaven Hartwell Islay "
    "Kingsmere Larkspur Moorcroft Newhaven Orrell Penrose Rookwood Sablewood "
    "Tamsin Ulverton Verity Wrenfield Altamira Borealis Cobalt Delphine Estuary "
    "Fairhaven Granite Harbourside Indigo Jadestone Kilnworth Lodestar Meridian "
    "Nimbus Obsidian Pinnacle Quarry Riverstone Saltire Tidewater Upland Vantor "
    "Whitlock Axton Brennock Castellan Duskwood Emberly Falconridge Glenmore Holloway"
).split()

FIRST_NAMES = (
    "Amelia Arjun Beatriz Chen Daniel Elena Farid Grace Hiroshi Ines Jonas Kavya "
    "Lars Mei Nadia Oliver Priya Rafael Sofia Tomasz Uma Victor Wen Yusuf Zara "
    "Anika Bruno Clara Dmitri Emre Fiona Gabriel Hana Ivan Julia Kenji Leila "
    "Marco Noor Oscar Paula Ravi Sven Tanvi Ugo Valeria Xin Yara"
).split()
LAST_NAMES = (
    "Abernathy Bauer Castillo Dubois Eriksen Fontaine Gupta Haddad Ito Jansen "
    "Kowalski Laurent Moreau Nakamura Okafor Petrov Quinn Rossi Schmidt Tanaka "
    "Umarov Varga Weber Xu Yamamoto Zielinski Almeida Brennan Costa Delacroix "
    "Engel Fischer Garcia Hoffmann Iyer Kaur Lindqvist Mendes Novak Ortega "
    "Pereira Rahman Svensson Thakur Vance Wagner"
).split()

# (need, state) -> call-report sentences. The first variant uses wording the
# keyword stub in graph_lab.py recognises; the second is a paraphrase.
CALL_REPORT_NOTES: dict[tuple[str, str], list[str]] = {
    ("FX_HEDGE", "decoy_text"): [
        "Treasurer reiterated that the board policy prohibits derivatives; FX exposure is managed as a natural hedge through local revenues.",
        "Board is firmly against using hedging instruments; local revenues offset most of the currency exposure.",
    ],
    ("FX_HEDGE", "hidden_need"): [
        "Treasurer worried about FX volatility as they plan to start sourcing components from Asia next year; asked about hedging programmes.",
        "Treasurer asked whether we could help lock in exchange rates for planned euro-denominated component purchases.",
    ],
    ("SCF", "need"): [
        "Procurement wants to extend payment terms with key suppliers without hurting the supply base; working capital is a board KPI.",
    ],
    ("SCF", "decoy_text"): [
        "Client said supplier finance was reviewed last year and rejected for accounting reasons; not a priority.",
        "Client looked at paying suppliers early through a bank programme last year and decided against it.",
    ],
    ("SCF", "hidden_need"): [
        "CFO flagged pressure on working capital and asked how peers fund their suppliers; interested in a supplier finance programme.",
        "CFO is under pressure to free up cash tied up in payables and wants ideas on funding the supply base.",
    ],
    ("DCM_BOND", "decoy_text"): [
        "Treasurer plans to repay the maturing bond from divestment proceeds; no refinancing needed.",
        "Treasurer expects to pay off next year's notes from cash on hand.",
    ],
    ("DCM_BOND", "hidden_need"): [
        "Treasurer is considering pre-funding 2028 maturities with an inaugural green bond and asked for a DCM update.",
        "Treasurer is thinking about tapping the debt capital markets well ahead of the 2028 maturities.",
    ],
    ("MA_ADVISORY", "decoy_text"): [
        "Client confirmed the press speculation is wrong; no acquisition plans this year and the corporate development team is being downsized.",
        "CEO dismissed the press reports and said the company will stay focused on organic growth.",
    ],
    ("MA_ADVISORY", "hidden_need"): [
        "CEO mentioned they are quietly screening bolt-on acquisition targets in adjacent markets and would welcome ideas.",
        "CEO wants to grow inorganically and asked for a list of mid-sized companies we think could be bought.",
    ],
}

BANK_NAME = "Northstar CIB"  # the (fictional) bank running the demo
COMPETITOR_BANKS = [
    "Atlas Capital",
    "Bridgewell Bank",
    "Crestline Securities",
    "Dovetail Markets",
    "Everest Banking Corp",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def months_back(n: int) -> list[date]:
    """First day of each of the last ``n`` months up to AS_OF, oldest first."""
    out: list[date] = []
    y, m = AS_OF.year, AS_OF.month
    for _ in range(n):
        out.append(date(y, m, 1))
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return list(reversed(out))


def rand_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, max(0, (end - start).days)))


def sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(round(value, 2)) if isinstance(value, float) else str(value)
    if isinstance(value, date):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


class Db:
    """Row buffers per table, written out as INSERT statements."""

    def __init__(self) -> None:
        self.rows: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        self.columns: dict[str, tuple[str, ...]] = {}

    def table(self, name: str, *columns: str) -> None:
        self.columns[name] = columns

    def add(self, name: str, **values: Any) -> None:
        cols = self.columns[name]
        missing = set(values) - set(cols)
        if missing:
            raise KeyError(f"{name}: unknown columns {missing}")
        self.rows[name].append(tuple(values.get(c) for c in cols))


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

DDL = """
DROP SCHEMA IF EXISTS refdata, crm, payments, products, wallet, pipeline, deals, events, analytics CASCADE;
CREATE SCHEMA refdata;
CREATE SCHEMA crm;
CREATE SCHEMA payments;
CREATE SCHEMA products;
CREATE SCHEMA wallet;
CREATE SCHEMA pipeline;
CREATE SCHEMA deals;
CREATE SCHEMA events;
CREATE SCHEMA analytics;

CREATE TABLE refdata.country (
    country_code      char(2) PRIMARY KEY,
    country_name      text NOT NULL,
    region            text NOT NULL,
    currency_code     char(3) NOT NULL,
    is_emerging_market boolean NOT NULL
);

CREATE TABLE refdata.industry (
    industry_code text PRIMARY KEY,
    industry_name text NOT NULL,
    sector        text NOT NULL
);

CREATE TABLE refdata.product (
    product_code   text PRIMARY KEY,
    product_name   text NOT NULL,
    business_line  text NOT NULL,      -- GB = Global Banking, TB = Transaction Banking, Markets
    product_family text NOT NULL       -- the wallet family the product's revenue counts toward
);

CREATE TABLE crm.client_group (
    client_group_id          text PRIMARY KEY,
    group_name               text NOT NULL,
    ultimate_parent_entity_id text,
    segment                  text NOT NULL,
    hq_country_code          char(2) NOT NULL REFERENCES refdata.country,
    industry_code            text NOT NULL REFERENCES refdata.industry,
    coverage_tier            text NOT NULL,
    client_since             date NOT NULL
);

CREATE TABLE crm.legal_entity (
    legal_entity_id          text PRIMARY KEY,
    legal_name               text NOT NULL,
    client_group_id          text REFERENCES crm.client_group,
    immediate_parent_entity_id text REFERENCES crm.legal_entity,
    entity_role              text NOT NULL,
    country_code             char(2) NOT NULL REFERENCES refdata.country,
    industry_code            text REFERENCES refdata.industry,
    lei_code                 text UNIQUE,
    incorporation_date       date,
    is_bank_client           boolean NOT NULL,
    annual_revenue_usd       numeric(18, 2)
);

ALTER TABLE crm.client_group
    ADD FOREIGN KEY (ultimate_parent_entity_id) REFERENCES crm.legal_entity;

CREATE TABLE crm.entity_ownership (
    ownership_id      text PRIMARY KEY,
    owner_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    owned_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    ownership_pct     numeric(5, 2) NOT NULL,
    effective_date    date NOT NULL,
    end_date          date
);

CREATE TABLE crm.banker (
    banker_id     text PRIMARY KEY,
    banker_name   text NOT NULL,
    banker_role   text NOT NULL,
    business_line text NOT NULL,
    region        text NOT NULL
);

CREATE TABLE crm.coverage_assignment (
    coverage_id     text PRIMARY KEY,
    client_group_id text NOT NULL REFERENCES crm.client_group,
    banker_id       text NOT NULL REFERENCES crm.banker,
    coverage_role   text NOT NULL,
    start_date      date NOT NULL,
    end_date        date
);

CREATE TABLE crm.contact (
    contact_id text PRIMARY KEY,
    full_name  text NOT NULL,
    linkedin_handle text
);

-- Employment history: one row per role a person held at a company. A person
-- who moved between companies has several rows.
CREATE TABLE crm.contact_role (
    contact_role_id text PRIMARY KEY,
    contact_id      text NOT NULL REFERENCES crm.contact,
    legal_entity_id text NOT NULL REFERENCES crm.legal_entity,
    job_title       text NOT NULL,
    is_board_seat   boolean NOT NULL,
    start_date      date NOT NULL,
    end_date        date
);

-- Call reports written by bankers after client meetings.
CREATE TABLE crm.call_report (
    call_report_id  text PRIMARY KEY,
    client_group_id text NOT NULL REFERENCES crm.client_group,
    legal_entity_id text REFERENCES crm.legal_entity,
    banker_id       text NOT NULL REFERENCES crm.banker,
    contact_id      text REFERENCES crm.contact,
    meeting_date    date NOT NULL,
    meeting_type    text NOT NULL,
    subject         text NOT NULL,
    notes           text NOT NULL,
    next_steps      text
);

CREATE TABLE payments.account (
    account_id      text PRIMARY KEY,
    legal_entity_id text NOT NULL REFERENCES crm.legal_entity,
    account_type    text NOT NULL,
    currency_code   char(3) NOT NULL,
    booking_country_code char(2) NOT NULL REFERENCES refdata.country,
    opened_date     date NOT NULL,
    closed_date     date
);

-- Monthly aggregate of payments that went through our accounts.
CREATE TABLE payments.payment_flow_monthly (
    flow_id                 text PRIMARY KEY,
    account_id              text NOT NULL REFERENCES payments.account,
    legal_entity_id         text NOT NULL REFERENCES crm.legal_entity,
    counterparty_entity_id  text REFERENCES crm.legal_entity,
    counterparty_name       text NOT NULL,
    flow_month              date NOT NULL,
    direction               text NOT NULL,      -- Outbound / Inbound
    payment_purpose         text NOT NULL,      -- Supplier, Customer receipt, Intercompany, Payroll, Tax
    currency_code           char(3) NOT NULL,
    counterparty_country_code char(2) REFERENCES refdata.country,
    transaction_count       integer NOT NULL,
    amount_usd              numeric(18, 2) NOT NULL
);

CREATE TABLE products.product_holding (
    holding_id        text PRIMARY KEY,
    legal_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    product_code      text NOT NULL REFERENCES refdata.product,
    start_date        date NOT NULL,
    end_date          date,
    limit_or_notional_usd numeric(18, 2),
    annual_revenue_usd numeric(18, 2) NOT NULL,
    status            text NOT NULL
);

CREATE TABLE wallet.client_financials (
    legal_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    fiscal_year       integer NOT NULL,
    revenue_usd       numeric(18, 2) NOT NULL,
    ebitda_usd        numeric(18, 2) NOT NULL,
    total_debt_usd    numeric(18, 2) NOT NULL,
    cash_usd          numeric(18, 2) NOT NULL,
    capex_usd         numeric(18, 2) NOT NULL,
    international_revenue_pct numeric(5, 2) NOT NULL,
    credit_rating     text NOT NULL,
    PRIMARY KEY (legal_entity_id, fiscal_year)
);

-- Estimated total banking spend of a client group per product family, and
-- what we earned from it.
CREATE TABLE wallet.wallet_estimate (
    client_group_id      text NOT NULL REFERENCES crm.client_group,
    fiscal_year          integer NOT NULL,
    product_family       text NOT NULL,
    estimated_wallet_usd numeric(18, 2) NOT NULL,
    our_revenue_usd      numeric(18, 2) NOT NULL,
    PRIMARY KEY (client_group_id, fiscal_year, product_family)
);

CREATE TABLE wallet.debt_instrument (
    instrument_id   text PRIMARY KEY,
    legal_entity_id text NOT NULL REFERENCES crm.legal_entity,
    instrument_type text NOT NULL,     -- Bond, Term Loan, RCF
    currency_code   char(3) NOT NULL,
    amount_usd      numeric(18, 2) NOT NULL,
    rate_type       text NOT NULL,     -- Fixed / Floating
    coupon_pct      numeric(6, 3),
    issue_date      date NOT NULL,
    maturity_date   date NOT NULL,
    lead_bank_name  text NOT NULL,
    our_role        text NOT NULL      -- Bookrunner, Participant, None
);

CREATE TABLE events.corporate_event (
    event_id          text PRIMARY KEY,
    legal_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    event_type        text NOT NULL,
    event_date        date NOT NULL,
    headline          text NOT NULL,
    source            text NOT NULL,
    related_entity_id text REFERENCES crm.legal_entity,
    country_code      char(2) REFERENCES refdata.country,
    amount_usd        numeric(18, 2)
);

CREATE TABLE pipeline.opportunity (
    opportunity_id      text PRIMARY KEY,
    client_group_id     text NOT NULL REFERENCES crm.client_group,
    legal_entity_id     text REFERENCES crm.legal_entity,
    product_code        text NOT NULL REFERENCES refdata.product,
    owner_banker_id     text NOT NULL REFERENCES crm.banker,
    origination_source  text NOT NULL,
    stage               text NOT NULL,   -- Identified, Qualified, Proposal, Mandated, Won, Lost
    expected_revenue_usd numeric(18, 2) NOT NULL,
    created_date        date NOT NULL,
    closed_date         date,
    loss_reason         text
);

CREATE TABLE deals.deal (
    deal_id           text PRIMARY KEY,
    deal_name         text NOT NULL,
    client_group_id   text REFERENCES crm.client_group,
    legal_entity_id   text NOT NULL REFERENCES crm.legal_entity,
    product_code      text NOT NULL REFERENCES refdata.product,
    announced_date    date NOT NULL,
    closed_date       date,
    deal_size_usd     numeric(18, 2) NOT NULL,
    outcome           text NOT NULL,    -- Executed, Lost to competitor
    our_role          text NOT NULL,    -- Sole advisor, Lead arranger, Bookrunner, Provider, None
    winning_bank_name text NOT NULL,
    our_fee_usd       numeric(18, 2) NOT NULL
);

CREATE TABLE deals.deal_party (
    deal_party_id   text PRIMARY KEY,
    deal_id         text NOT NULL REFERENCES deals.deal,
    legal_entity_id text NOT NULL REFERENCES crm.legal_entity,
    party_role      text NOT NULL       -- Target, Seller, Co-investor, Guarantor
);
"""

VIEWS = """
-- Every legal entity of a client group, with its depth below the ultimate
-- parent, resolved through the ownership chain (not the flat client_group_id).
CREATE VIEW analytics.group_entity_hierarchy AS
WITH RECURSIVE tree AS (
    SELECT g.client_group_id, e.legal_entity_id, NULL::text AS parent_entity_id,
           0 AS depth, e.legal_name::text AS ownership_path
    FROM crm.client_group g
    JOIN crm.legal_entity e ON e.legal_entity_id = g.ultimate_parent_entity_id
    UNION ALL
    SELECT t.client_group_id, o.owned_entity_id, o.owner_entity_id, t.depth + 1,
           t.ownership_path || ' > ' || c.legal_name
    FROM tree t
    JOIN crm.entity_ownership o
      ON o.owner_entity_id = t.legal_entity_id AND o.end_date IS NULL AND o.ownership_pct >= 50
    JOIN crm.legal_entity c ON c.legal_entity_id = o.owned_entity_id
    WHERE t.depth < 6
)
SELECT client_group_id, legal_entity_id, parent_entity_id, depth, ownership_path FROM tree;

-- One row per relationship edge between two legal entities, from every silo.
-- This is the knowledge-graph edge list expressed in SQL.
CREATE VIEW analytics.entity_relationship AS
SELECT o.owner_entity_id AS from_entity_id, o.owned_entity_id AS to_entity_id,
       CASE WHEN o.ownership_pct >= 50 THEN 'owns' ELSE 'holds_minority_stake_in' END AS relationship_type,
       'Ownership ' || o.ownership_pct || '%' AS evidence, o.effective_date AS valid_from, o.end_date AS valid_to
FROM crm.entity_ownership o
UNION ALL
SELECT f.legal_entity_id, f.counterparty_entity_id, 'pays_supplier',
       'Supplier payments USD ' || round(sum(f.amount_usd) / 1e6, 1) || 'm over ' || count(DISTINCT f.flow_month) || ' months',
       min(f.flow_month), NULL
FROM payments.payment_flow_monthly f
WHERE f.counterparty_entity_id IS NOT NULL AND f.payment_purpose = 'Supplier'
GROUP BY f.legal_entity_id, f.counterparty_entity_id
HAVING sum(f.amount_usd) >= 5000000
UNION ALL
SELECT a.legal_entity_id, b.legal_entity_id,
       CASE WHEN a.is_board_seat AND b.is_board_seat THEN 'shared_board_member' ELSE 'shared_person' END,
       c.full_name || ': ' || a.job_title || ' -> ' || b.job_title, LEAST(a.start_date, b.start_date), NULL
FROM crm.contact_role a
JOIN crm.contact_role b ON a.contact_id = b.contact_id AND a.legal_entity_id <> b.legal_entity_id
JOIN crm.contact c ON c.contact_id = a.contact_id
UNION ALL
SELECT d.legal_entity_id, p.legal_entity_id, 'deal_' || lower(p.party_role),
       d.deal_name, d.announced_date, NULL
FROM deals.deal d JOIN deals.deal_party p ON p.deal_id = d.deal_id;
"""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class Generator:
    def __init__(self, seed: int = SEED) -> None:
        self.rng = random.Random(seed)
        self.db = Db()
        self.used_names: set[str] = set()
        self.counters: dict[str, int] = defaultdict(int)
        self.entities: dict[str, dict[str, Any]] = {}
        self.groups: dict[str, dict[str, Any]] = {}
        self.group_entities: dict[str, list[str]] = defaultdict(list)
        self.states: dict[str, dict[str, str]] = {}
        self.contacts: dict[str, dict[str, Any]] = {}
        self.bankers: dict[str, dict[str, Any]] = {}
        self.holdings: list[dict[str, Any]] = []
        self.truth: dict[str, Any] = {"as_of_date": AS_OF.isoformat()}
        self.questions: list[dict[str, Any]] = []
        self.event_log: list[dict[str, Any]] = []
        self.deal_names: dict[str, str] = {}
        self._declare_tables()

    # -- ids & names ---------------------------------------------------------

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] += 1
        return f"{prefix}{self.counters[prefix]:05d}"

    def company_stem(self, industry: str) -> str:
        for _ in range(500):
            stem = (
                f"{self.rng.choice(NAME_STEMS)} {self.rng.choice(IND_WORDS[industry])}"
            )
            if stem not in self.used_names:
                self.used_names.add(stem)
                return stem
        raise RuntimeError("ran out of company names")

    def person_name(self) -> str:
        for _ in range(500):
            name = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
            if name not in self.used_names:
                self.used_names.add(name)
                return name
        raise RuntimeError("ran out of person names")

    def _declare_tables(self) -> None:
        t = self.db.table
        t(
            "refdata.country",
            "country_code",
            "country_name",
            "region",
            "currency_code",
            "is_emerging_market",
        )
        t("refdata.industry", "industry_code", "industry_name", "sector")
        t(
            "refdata.product",
            "product_code",
            "product_name",
            "business_line",
            "product_family",
        )
        t(
            "crm.client_group",
            "client_group_id",
            "group_name",
            "ultimate_parent_entity_id",
            "segment",
            "hq_country_code",
            "industry_code",
            "coverage_tier",
            "client_since",
        )
        t(
            "crm.legal_entity",
            "legal_entity_id",
            "legal_name",
            "client_group_id",
            "immediate_parent_entity_id",
            "entity_role",
            "country_code",
            "industry_code",
            "lei_code",
            "incorporation_date",
            "is_bank_client",
            "annual_revenue_usd",
        )
        t(
            "crm.entity_ownership",
            "ownership_id",
            "owner_entity_id",
            "owned_entity_id",
            "ownership_pct",
            "effective_date",
            "end_date",
        )
        t(
            "crm.banker",
            "banker_id",
            "banker_name",
            "banker_role",
            "business_line",
            "region",
        )
        t(
            "crm.coverage_assignment",
            "coverage_id",
            "client_group_id",
            "banker_id",
            "coverage_role",
            "start_date",
            "end_date",
        )
        t("crm.contact", "contact_id", "full_name", "linkedin_handle")
        t(
            "crm.contact_role",
            "contact_role_id",
            "contact_id",
            "legal_entity_id",
            "job_title",
            "is_board_seat",
            "start_date",
            "end_date",
        )
        t(
            "crm.call_report",
            "call_report_id",
            "client_group_id",
            "legal_entity_id",
            "banker_id",
            "contact_id",
            "meeting_date",
            "meeting_type",
            "subject",
            "notes",
            "next_steps",
        )
        t(
            "payments.account",
            "account_id",
            "legal_entity_id",
            "account_type",
            "currency_code",
            "booking_country_code",
            "opened_date",
            "closed_date",
        )
        t(
            "payments.payment_flow_monthly",
            "flow_id",
            "account_id",
            "legal_entity_id",
            "counterparty_entity_id",
            "counterparty_name",
            "flow_month",
            "direction",
            "payment_purpose",
            "currency_code",
            "counterparty_country_code",
            "transaction_count",
            "amount_usd",
        )
        t(
            "products.product_holding",
            "holding_id",
            "legal_entity_id",
            "product_code",
            "start_date",
            "end_date",
            "limit_or_notional_usd",
            "annual_revenue_usd",
            "status",
        )
        t(
            "wallet.client_financials",
            "legal_entity_id",
            "fiscal_year",
            "revenue_usd",
            "ebitda_usd",
            "total_debt_usd",
            "cash_usd",
            "capex_usd",
            "international_revenue_pct",
            "credit_rating",
        )
        t(
            "wallet.wallet_estimate",
            "client_group_id",
            "fiscal_year",
            "product_family",
            "estimated_wallet_usd",
            "our_revenue_usd",
        )
        t(
            "wallet.debt_instrument",
            "instrument_id",
            "legal_entity_id",
            "instrument_type",
            "currency_code",
            "amount_usd",
            "rate_type",
            "coupon_pct",
            "issue_date",
            "maturity_date",
            "lead_bank_name",
            "our_role",
        )
        t(
            "events.corporate_event",
            "event_id",
            "legal_entity_id",
            "event_type",
            "event_date",
            "headline",
            "source",
            "related_entity_id",
            "country_code",
            "amount_usd",
        )
        t(
            "pipeline.opportunity",
            "opportunity_id",
            "client_group_id",
            "legal_entity_id",
            "product_code",
            "owner_banker_id",
            "origination_source",
            "stage",
            "expected_revenue_usd",
            "created_date",
            "closed_date",
            "loss_reason",
        )
        t(
            "deals.deal",
            "deal_id",
            "deal_name",
            "client_group_id",
            "legal_entity_id",
            "product_code",
            "announced_date",
            "closed_date",
            "deal_size_usd",
            "outcome",
            "our_role",
            "winning_bank_name",
            "our_fee_usd",
        )
        t(
            "deals.deal_party",
            "deal_party_id",
            "deal_id",
            "legal_entity_id",
            "party_role",
        )

    # -- reference -----------------------------------------------------------

    def build_refdata(self) -> None:
        for code, name, region, ccy, em in COUNTRIES:
            self.db.add(
                "refdata.country",
                country_code=code,
                country_name=name,
                region=region,
                currency_code=ccy,
                is_emerging_market=em,
            )
        for code, name, sector, _ in INDUSTRIES:
            self.db.add(
                "refdata.industry",
                industry_code=code,
                industry_name=name,
                sector=sector,
            )
        for code, name, line, fam in PRODUCTS:
            self.db.add(
                "refdata.product",
                product_code=code,
                product_name=name,
                business_line=line,
                product_family=fam,
            )

    # -- entities ------------------------------------------------------------

    def add_entity(
        self,
        name: str,
        country: str,
        role: str,
        industry: str | None,
        group_id: str | None,
        parent: str | None,
        revenue: float | None,
        incorporated: date | None = None,
        pct: float = 100.0,
    ) -> str:
        eid = self.next_id("LE")
        inc = incorporated or rand_date(self.rng, date(1960, 1, 1), date(2018, 12, 31))
        self.entities[eid] = {
            "id": eid,
            "name": name,
            "country": country,
            "role": role,
            "industry": industry,
            "group": group_id,
            "parent": parent,
            "revenue": revenue,
            "incorporated": inc,
        }
        self.db.add(
            "crm.legal_entity",
            legal_entity_id=eid,
            legal_name=name,
            client_group_id=group_id,
            immediate_parent_entity_id=parent,
            entity_role=role,
            country_code=country,
            industry_code=industry,
            lei_code=f"5493{self.rng.randrange(10**15):015d}{self.rng.randint(10, 99)}",
            incorporation_date=inc,
            is_bank_client=group_id is not None,
            annual_revenue_usd=round(revenue, 2) if revenue else None,
        )
        if parent:
            self.add_ownership(parent, eid, pct, max(inc, date(2000, 1, 1)))
        if group_id:
            self.group_entities[group_id].append(eid)
        return eid

    def add_ownership(
        self,
        owner: str,
        owned: str,
        pct: float,
        effective: date,
        end: date | None = None,
    ) -> None:
        self.db.add(
            "crm.entity_ownership",
            ownership_id=self.next_id("OWN"),
            owner_entity_id=owner,
            owned_entity_id=owned,
            ownership_pct=pct,
            effective_date=effective,
            end_date=end,
        )

    def build_groups(self, n_groups: int = 30, n_complex: int = 15) -> None:
        industries = [i[0] for i in INDUSTRIES]
        for gi in range(n_groups):
            gid = f"CG{gi + 1:03d}"
            complex_group = gi < n_complex
            industry = industries[gi % len(industries)]
            hq = HQ_COUNTRIES[gi % len(HQ_COUNTRIES)]
            stem = self.company_stem(industry)
            revenue = (
                self.rng.uniform(15e9, 90e9)
                if complex_group
                else self.rng.uniform(2e9, 15e9)
            )
            self.groups[gid] = {
                "id": gid,
                "name": stem,
                "industry": industry,
                "hq": hq,
                "complex": complex_group,
                "revenue": revenue,
            }
            up_name = f"{stem} {PARENT_SUFFIX[hq]}"
            up = self.add_entity(
                up_name, hq, "Ultimate Parent", industry, gid, None, revenue * 0.35
            )
            self.groups[gid]["up"] = up
            self.db.add(
                "crm.client_group",
                client_group_id=gid,
                group_name=stem,
                ultimate_parent_entity_id=up,
                segment="Global Corporates" if complex_group else "Large Corporates",
                hq_country_code=hq,
                industry_code=industry,
                coverage_tier="Strategic" if complex_group else "Core",
                client_since=rand_date(self.rng, date(1995, 1, 1), date(2018, 1, 1)),
            )
            if complex_group:
                self._complex_hierarchy(gid, stem, industry, hq, up, revenue)
            else:
                self._simple_hierarchy(gid, stem, industry, hq, up, revenue)

    def _opco_name(self, stem: str, industry: str, country: str, acquired: bool) -> str:
        if acquired:
            # An acquired brand keeps its own name: a name search won't find it.
            return f"{self.company_stem(industry)} {LEGAL_SUFFIX[country]}"
        cname = next(c[1] for c in COUNTRIES if c[0] == country)
        return f"{stem} ({cname}) {LEGAL_SUFFIX[country]}"

    def _complex_hierarchy(
        self, gid: str, stem: str, industry: str, hq: str, up: str, revenue: float
    ) -> None:
        regions = ["Americas", "EMEA", "APAC"]
        self.rng.shuffle(regions)
        for region in regions[: self.rng.choice([2, 3])]:
            hub = REGIONAL_HUBS[region]
            holdco = self.add_entity(
                f"{stem} {region} Holdings {LEGAL_SUFFIX[hub]}",
                hub,
                "Regional Holding",
                industry,
                gid,
                up,
                None,
            )
            opco_countries = self.rng.sample(
                REGION_OPCOS[region], k=min(3, len(REGION_OPCOS[region]))
            )
            for country in opco_countries:
                acquired = self.rng.random() < 0.3
                opco = self.add_entity(
                    self._opco_name(stem, industry, country, acquired),
                    country,
                    "Operating Subsidiary",
                    industry,
                    gid,
                    holdco,
                    revenue * self.rng.uniform(0.04, 0.12),
                    pct=100.0 if not acquired else self.rng.choice([100.0, 80.0, 75.0]),
                )
                if self.rng.random() < 0.35:
                    # A fourth level: a sub-subsidiary of the operating company.
                    sub_country = country
                    self.add_entity(
                        f"{self.company_stem(industry)} {LEGAL_SUFFIX[sub_country]}",
                        sub_country,
                        "Operating Subsidiary",
                        industry,
                        gid,
                        opco,
                        revenue * self.rng.uniform(0.01, 0.03),
                        pct=self.rng.choice([100.0, 60.0, 51.0]),
                    )
        fin_country = self.rng.choice(["LU", "IE", "NL"])
        self.add_entity(
            f"{stem} Finance {LEGAL_SUFFIX[fin_country]}",
            fin_country,
            "Finance Vehicle",
            industry,
            gid,
            up,
            None,
        )

    def _simple_hierarchy(
        self, gid: str, stem: str, industry: str, hq: str, up: str, revenue: float
    ) -> None:
        region = REGION[hq] if REGION[hq] in REGION_OPCOS else "EMEA"
        options = [c for c in REGION_OPCOS[region] if c != hq]
        for country in self.rng.sample(options, k=self.rng.randint(1, 2)):
            self.add_entity(
                self._opco_name(stem, industry, country, False),
                country,
                "Operating Subsidiary",
                industry,
                gid,
                up,
                revenue * self.rng.uniform(0.1, 0.25),
            )

    def build_non_clients(self, n: int = 70) -> None:
        """Suppliers, customers and targets that are not bank clients."""
        self.non_clients: list[str] = []
        industries = [i[0] for i in INDUSTRIES]
        for _ in range(n):
            ind = self.rng.choice(industries)
            country = self.rng.choice(
                [c[0] for c in COUNTRIES if c[0] not in ("LU", "IE")]
            )
            name = f"{self.company_stem(ind)} {LEGAL_SUFFIX[country]}"
            eid = self.add_entity(
                name,
                country,
                "Independent Company",
                ind,
                None,
                None,
                self.rng.uniform(2e8, 6e9),
            )
            self.non_clients.append(eid)

    # -- people --------------------------------------------------------------

    def build_bankers(self) -> None:
        self.rms: list[str] = []
        self.specialists: dict[str, list[str]] = defaultdict(list)
        for region in ("Americas", "EMEA", "APAC"):
            for _ in range(4):
                bid = self.next_id("BK")
                self.bankers[bid] = {
                    "name": self.person_name(),
                    "role": "Relationship Manager",
                }
                self.db.add(
                    "crm.banker",
                    banker_id=bid,
                    banker_name=self.bankers[bid]["name"],
                    banker_role="Relationship Manager",
                    business_line="Coverage",
                    region=region,
                )
                self.rms.append(bid)
        for line in ("GB", "TB", "Markets"):
            for region in ("Americas", "EMEA", "APAC"):
                bid = self.next_id("BK")
                self.bankers[bid] = {
                    "name": self.person_name(),
                    "role": "Product Specialist",
                }
                self.db.add(
                    "crm.banker",
                    banker_id=bid,
                    banker_name=self.bankers[bid]["name"],
                    banker_role="Product Specialist",
                    business_line=line,
                    region=region,
                )
                self.specialists[line].append(bid)
        for i, gid in enumerate(self.groups):
            rm = self.rms[i % len(self.rms)]
            self.groups[gid]["rm"] = rm
            self.db.add(
                "crm.coverage_assignment",
                coverage_id=self.next_id("COV"),
                client_group_id=gid,
                banker_id=rm,
                coverage_role="Senior Relationship Manager",
                start_date=rand_date(self.rng, date(2018, 1, 1), date(2023, 1, 1)),
                end_date=None,
            )
            for line in ("GB", "TB", "Markets"):
                self.db.add(
                    "crm.coverage_assignment",
                    coverage_id=self.next_id("COV"),
                    client_group_id=gid,
                    banker_id=self.rng.choice(self.specialists[line]),
                    coverage_role=f"{line} Product Partner",
                    start_date=rand_date(self.rng, date(2019, 1, 1), date(2024, 1, 1)),
                    end_date=None,
                )

    def add_contact(self, name: str | None = None) -> str:
        cid = self.next_id("CT")
        full = name or self.person_name()
        self.contacts[cid] = {"name": full, "roles": []}
        self.db.add(
            "crm.contact",
            contact_id=cid,
            full_name=full,
            linkedin_handle=full.lower().replace(" ", "-")
            + f"-{self.rng.randint(100, 999)}",
        )
        return cid

    def add_role(
        self,
        cid: str,
        entity: str,
        title: str,
        start: date,
        end: date | None = None,
        board: bool = False,
    ) -> None:
        self.contacts[cid]["roles"].append(
            {
                "entity": entity,
                "title": title,
                "start": start,
                "end": end,
                "board": board,
            }
        )
        self.db.add(
            "crm.contact_role",
            contact_role_id=self.next_id("CR"),
            contact_id=cid,
            legal_entity_id=entity,
            job_title=title,
            is_board_seat=board,
            start_date=start,
            end_date=end,
        )

    def build_contacts(self) -> None:
        for gid, g in self.groups.items():
            g["contacts"] = {}
            for title in (
                "Group CFO",
                "Group Treasurer",
                "Chief Executive Officer",
                "Head of Procurement",
            ):
                cid = self.add_contact()
                self.add_role(
                    cid,
                    g["up"],
                    title,
                    rand_date(self.rng, date(2015, 1, 1), date(2023, 6, 1)),
                )
                g["contacts"][title] = cid
            if g["complex"]:
                cid = self.add_contact()
                self.add_role(
                    cid, g["up"], "Head of Corporate Development", date(2021, 3, 1)
                )
                g["contacts"]["Head of Corporate Development"] = cid
                for eid in self.group_entities[gid]:
                    if (
                        self.entities[eid]["role"] == "Operating Subsidiary"
                        and self.rng.random() < 0.4
                    ):
                        cid = self.add_contact()
                        self.add_role(cid, eid, "Finance Director", date(2020, 1, 1))
        for eid in self.non_clients:
            cid = self.add_contact()
            self.add_role(
                cid,
                eid,
                self.rng.choice(["CFO", "Chief Executive Officer"]),
                date(2019, 1, 1),
            )

    # -- experiment 1 states -------------------------------------------------

    def assign_states(self) -> None:
        """Pick a hidden state per (group, need). Data is then generated from it.

        need         true need, structured signals present, product not held
        hidden_need  true need, signal only in call-report text
        latent       true need, no observable signal at all
        held         product already held somewhere in the group
        decoy_sub    held only at a subsidiary (looks like a gap at parent level)
        decoy_text   structured signal present, but the client said no
        decoy_struct structured signal present, no need (e.g. a competitor already
                     provides it, which we cannot see)
        none         no need, no signal
        """
        weights = {
            "need": 0.27,
            "hidden_need": 0.07,
            "latent": 0.05,
            "held": 0.22,
            "decoy_sub": 0.09,
            "decoy_text": 0.08,
            "decoy_struct": 0.07,
            "none": 0.20,
        }
        allowed = {
            "FX_HEDGE": list(weights),
            "SCF": [
                "need",
                "hidden_need",
                "latent",
                "held",
                "decoy_text",
                "decoy_struct",
                "none",
            ],
            "LIQ_POOL": ["need", "held", "decoy_sub", "decoy_struct", "none"],
            "DCM_BOND": ["need", "hidden_need", "decoy_text", "none"],
            "MA_ADVISORY": ["need", "hidden_need", "decoy_text", "none", "held"],
            "TRADE_FIN": [
                "need",
                "latent",
                "held",
                "decoy_sub",
                "decoy_struct",
                "none",
            ],
            "IRS": ["need", "held", "decoy_sub", "decoy_struct", "none"],
        }
        for gid, g in self.groups.items():
            n_countries = len(
                {self.entities[e]["country"] for e in self.group_entities[gid]}
            )
            self.states[gid] = {}
            for need in NEEDS:
                options = list(allowed[need])
                if need == "LIQ_POOL" and n_countries < 4:
                    options = ["none", "held"]
                w = [weights[o] for o in options]
                self.states[gid][need] = self.rng.choices(options, weights=w)[0]

    # -- products ------------------------------------------------------------

    def add_holding(
        self,
        entity: str,
        product: str,
        start: date,
        notional: float | None,
        end: date | None = None,
    ) -> None:
        rev = (notional or 5e7) * self.rng.uniform(0.0008, 0.004)
        self.holdings.append(
            {"entity": entity, "product": product, "start": start, "end": end}
        )
        self.db.add(
            "products.product_holding",
            holding_id=self.next_id("PH"),
            legal_entity_id=entity,
            product_code=product,
            start_date=start,
            end_date=end,
            limit_or_notional_usd=round(notional, 2) if notional else None,
            annual_revenue_usd=round(rev, 2),
            status="Active" if end is None or end > AS_OF else "Closed",
        )

    def held_products(self, gid: str) -> set[str]:
        ents = set(self.group_entities[gid])
        return {
            h["product"]
            for h in self.holdings
            if h["entity"] in ents and h["end"] is None
        }

    def build_holdings(self) -> None:
        old = (date(2016, 1, 1), date(2023, 6, 30))
        for gid, g in self.groups.items():
            ents = self.group_entities[gid]
            up = g["up"]
            opcos = [
                e for e in ents if self.entities[e]["role"] == "Operating Subsidiary"
            ]
            fin = [e for e in ents if self.entities[e]["role"] == "Finance Vehicle"]
            # Baseline relationship products every client has.
            self.add_holding(up, "RCF", rand_date(self.rng, *old), g["revenue"] * 0.05)
            for e in [up, *opcos]:
                if self.rng.random() < 0.85:
                    self.add_holding(e, "CASH_MGMT", rand_date(self.rng, *old), None)
                    if self.rng.random() < 0.5:
                        self.add_holding(e, "FX_SPOT", rand_date(self.rng, *old), None)
            if self.rng.random() < 0.4:
                self.add_holding(up, "PAYABLES", rand_date(self.rng, *old), None)
            if (
                g["industry"] in ("METL", "ENER", "CHEM", "AUTO", "FOOD")
                and self.rng.random() < 0.6
            ):
                self.add_holding(
                    up, "COMMOD_HEDGE", rand_date(self.rng, *old), g["revenue"] * 0.02
                )
            st = self.states[gid]
            for need in ("FX_HEDGE", "SCF", "LIQ_POOL", "TRADE_FIN", "IRS"):
                s = st[need]
                if s == "held":
                    self.add_holding(
                        up, need, rand_date(self.rng, *old), g["revenue"] * 0.03
                    )
                elif s == "decoy_sub":
                    holder = (
                        (fin or opcos or [up])[0]
                        if need == "IRS"
                        else self.rng.choice(opcos or [up])
                    )
                    self.add_holding(
                        holder, need, rand_date(self.rng, *old), g["revenue"] * 0.02
                    )
            if st["MA_ADVISORY"] == "held":
                pass  # handled as a live mandate in the pipeline instead

    # -- accounts & flows ----------------------------------------------------

    def build_accounts_and_flows(self) -> None:
        months = months_back(12)
        for gid, g in self.groups.items():
            st = self.states[gid]
            ents = self.group_entities[gid]
            g["accounts"] = {}
            for e in ents:
                ent = self.entities[e]
                if ent["role"] in (
                    "Ultimate Parent",
                    "Operating Subsidiary",
                    "Regional Holding",
                ) or (ent["role"] == "Finance Vehicle"):
                    if (
                        ent["role"] == "Operating Subsidiary"
                        and self.rng.random() < 0.15
                    ):
                        continue  # banked elsewhere: no visibility of its flows
                    acc = self.next_id("AC")
                    g["accounts"][e] = acc
                    self.db.add(
                        "payments.account",
                        account_id=acc,
                        legal_entity_id=e,
                        account_type="Operating"
                        if ent["role"] != "Finance Vehicle"
                        else "Treasury",
                        currency_code=CCY[ent["country"]],
                        booking_country_code=ent["country"],
                        opened_date=max(ent["incorporated"], date(2005, 1, 1)),
                        closed_date=None,
                    )
            fx_signal = st["FX_HEDGE"] in (
                "need",
                "held",
                "decoy_sub",
                "decoy_text",
                "decoy_struct",
            )
            scf_signal = st["SCF"] in ("need", "held", "decoy_text", "decoy_struct")
            pool_signal = st["LIQ_POOL"] in (
                "need",
                "held",
                "decoy_sub",
                "decoy_struct",
            )
            spend_scale = g["revenue"] / 12 * 0.45
            # Pick suppliers for the group.
            supplier_pool = self.rng.sample(self.non_clients, k=6)
            g["suppliers"] = supplier_pool
            for e, acc in g["accounts"].items():
                ent = self.entities[e]
                if ent["role"] not in ("Operating Subsidiary", "Ultimate Parent"):
                    continue
                func_ccy = CCY[ent["country"]]
                weight = (ent["revenue"] or g["revenue"] * 0.2) / g["revenue"]
                entity_spend = spend_scale * weight
                lines: list[tuple[str | None, str, str, str, float, str]] = []
                # (counterparty id, name, ccy, country, share, purpose)
                top_share = 0.55 if scf_signal else 0.18
                chosen = self.rng.sample(supplier_pool, k=3)
                for i, sup in enumerate(chosen):
                    sup_ent = self.entities[sup]
                    if fx_signal and i < 2:
                        ccy = (
                            CCY[sup_ent["country"]]
                            if CCY[sup_ent["country"]] != func_ccy
                            else "USD"
                        )
                        if ccy == func_ccy:
                            ccy = "EUR" if func_ccy != "EUR" else "USD"
                    else:
                        ccy = func_ccy
                    lines.append(
                        (
                            sup,
                            sup_ent["name"],
                            ccy,
                            sup_ent["country"],
                            top_share / 3,
                            "Supplier",
                        )
                    )
                lines.append(
                    (
                        None,
                        "Other suppliers (aggregated)",
                        func_ccy,
                        ent["country"],
                        1 - top_share,
                        "Supplier",
                    )
                )
                if fx_signal or self.rng.random() < 0.25:
                    foreign = "USD" if func_ccy != "USD" else "EUR"
                    share = 0.4 if fx_signal else 0.04
                    lines.append(
                        (
                            None,
                            "Overseas suppliers (aggregated)",
                            foreign,
                            None,
                            share,
                            "Supplier",
                        )
                    )
                lines.append(
                    (None, "Payroll", func_ccy, ent["country"], 0.25, "Payroll")
                )
                lines.append(
                    (
                        None,
                        "Customer receipts (aggregated)",
                        func_ccy,
                        ent["country"],
                        1.3,
                        "Customer receipt",
                    )
                )
                if ent["role"] == "Operating Subsidiary" and ent["parent"]:
                    parent = ent["parent"]
                    ic_share = 0.35 if pool_signal else 0.04
                    lines.append(
                        (
                            parent,
                            self.entities[parent]["name"],
                            func_ccy,
                            self.entities[parent]["country"],
                            ic_share,
                            "Intercompany",
                        )
                    )
                for cp, cp_name, ccy, cp_country, share, purpose in lines:
                    direction = (
                        "Inbound" if purpose == "Customer receipt" else "Outbound"
                    )
                    for m in months:
                        amt = entity_spend * share * self.rng.uniform(0.8, 1.2)
                        self.db.add(
                            "payments.payment_flow_monthly",
                            flow_id=self.next_id("PF"),
                            account_id=acc,
                            legal_entity_id=e,
                            counterparty_entity_id=cp,
                            counterparty_name=cp_name,
                            flow_month=m,
                            direction=direction,
                            payment_purpose=purpose,
                            currency_code=ccy,
                            counterparty_country_code=cp_country,
                            transaction_count=max(
                                1, int(amt / self.rng.uniform(2e5, 2e6))
                            ),
                            amount_usd=round(amt, 2),
                        )

    # -- debt, financials, wallet -------------------------------------------

    def build_financials_debt_wallet(self) -> None:
        ratings = ["AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+"]
        for gid, g in self.groups.items():
            st = self.states[gid]
            up = g["up"]
            rating = self.rng.choice(ratings)
            g["rating"] = rating
            for fy in (2023, 2024, 2025):
                growth = (1 + self.rng.uniform(-0.03, 0.08)) ** (fy - 2025)
                rev = g["revenue"] * growth
                self.db.add(
                    "wallet.client_financials",
                    legal_entity_id=up,
                    fiscal_year=fy,
                    revenue_usd=round(rev, 2),
                    ebitda_usd=round(rev * self.rng.uniform(0.08, 0.22), 2),
                    total_debt_usd=round(rev * self.rng.uniform(0.2, 0.6), 2),
                    cash_usd=round(rev * self.rng.uniform(0.05, 0.15), 2),
                    capex_usd=round(rev * self.rng.uniform(0.03, 0.09), 2),
                    international_revenue_pct=round(
                        self.rng.uniform(25, 80)
                        if g["complex"]
                        else self.rng.uniform(5, 35),
                        2,
                    ),
                    credit_rating=rating,
                )
            fin = [
                e
                for e in self.group_entities[gid]
                if self.entities[e]["role"] == "Finance Vehicle"
            ]
            issuer = fin[0] if fin else up
            # Bonds
            n_bonds = 3 if g["complex"] else 1
            for i in range(n_bonds):
                if i == 0 and st["DCM_BOND"] in ("need", "decoy_text"):
                    maturity = rand_date(
                        self.rng,
                        AS_OF + timedelta(days=60),
                        AS_OF + timedelta(days=330),
                    )
                else:
                    maturity = rand_date(
                        self.rng, AS_OF + timedelta(days=500), date(2034, 12, 31)
                    )
                issue = maturity - timedelta(days=365 * self.rng.choice([5, 7, 10]))
                low_share = st["DCM_BOND"] in ("need", "decoy_text", "hidden_need")
                role = "None" if low_share or self.rng.random() < 0.5 else "Bookrunner"
                self.db.add(
                    "wallet.debt_instrument",
                    instrument_id=self.next_id("DI"),
                    legal_entity_id=issuer,
                    instrument_type="Bond",
                    currency_code=self.rng.choice(["USD", "EUR"]),
                    amount_usd=round(g["revenue"] * self.rng.uniform(0.03, 0.08), 2),
                    rate_type="Fixed",
                    coupon_pct=round(self.rng.uniform(1.5, 5.5), 3),
                    issue_date=issue,
                    maturity_date=maturity,
                    lead_bank_name=self.rng.choice(COMPETITOR_BANKS)
                    if role == "None"
                    else BANK_NAME,
                    our_role=role,
                )
            # Term loans: drive the IRS signal.
            if st["IRS"] in ("need", "held", "decoy_sub", "decoy_struct"):
                amount = max(6e8, g["revenue"] * self.rng.uniform(0.04, 0.08))
                self.db.add(
                    "wallet.debt_instrument",
                    instrument_id=self.next_id("DI"),
                    legal_entity_id=issuer,
                    instrument_type="Term Loan",
                    currency_code="USD",
                    amount_usd=round(amount, 2),
                    rate_type="Floating",
                    coupon_pct=None,
                    issue_date=rand_date(self.rng, date(2023, 1, 1), date(2025, 6, 30)),
                    maturity_date=rand_date(
                        self.rng, date(2029, 1, 1), date(2031, 12, 31)
                    ),
                    lead_bank_name=self.rng.choice([BANK_NAME, *COMPETITOR_BANKS]),
                    our_role=self.rng.choice(["Participant", "Bookrunner"]),
                )
            else:
                self.db.add(
                    "wallet.debt_instrument",
                    instrument_id=self.next_id("DI"),
                    legal_entity_id=up,
                    instrument_type="Term Loan",
                    currency_code="USD",
                    amount_usd=round(g["revenue"] * 0.01, 2),
                    rate_type="Fixed",
                    coupon_pct=round(self.rng.uniform(3, 6), 3),
                    issue_date=date(2022, 3, 1),
                    maturity_date=date(2028, 3, 1),
                    lead_bank_name=self.rng.choice(COMPETITOR_BANKS),
                    our_role="None",
                )
            held = self.held_products(gid)
            for fy in (2024, 2025):
                for fam in FAMILIES:
                    wallet = g["revenue"] * self.rng.uniform(0.0002, 0.0012)
                    fam_held = any(PRODUCT_FAMILY[p] == fam for p in held)
                    share = (
                        self.rng.uniform(0.15, 0.4)
                        if fam_held
                        else self.rng.uniform(0.0, 0.06)
                    )
                    if fam == "Capital Markets" and st["DCM_BOND"] in (
                        "need",
                        "decoy_text",
                        "hidden_need",
                    ):
                        share = self.rng.uniform(0.0, 0.05)
                    self.db.add(
                        "wallet.wallet_estimate",
                        client_group_id=gid,
                        fiscal_year=fy,
                        product_family=fam,
                        estimated_wallet_usd=round(wallet, 2),
                        our_revenue_usd=round(wallet * share, 2),
                    )

    # -- events & call reports for experiment 1 ------------------------------

    def add_event(
        self,
        entity: str,
        etype: str,
        when: date,
        headline: str,
        source: str,
        related: str | None = None,
        country: str | None = None,
        amount: float | None = None,
    ) -> str:
        evid = self.next_id("EV")
        self.event_log.append({"entity": entity, "date": when, "type": etype})
        self.db.add(
            "events.corporate_event",
            event_id=evid,
            legal_entity_id=entity,
            event_type=etype,
            event_date=when,
            headline=headline,
            source=source,
            related_entity_id=related,
            country_code=country,
            amount_usd=round(amount, 2) if amount else None,
        )
        return evid

    def build_recent_signals(self) -> None:
        """Recent events, new subsidiaries and call reports driven by need states."""
        recent = (AS_OF - timedelta(days=170), AS_OF - timedelta(days=5))
        for gid, g in self.groups.items():
            st = self.states[gid]
            up = g["up"]
            g["notes"] = []  # (text, subject) snippets for call reports
            # M&A
            if st["MA_ADVISORY"] in ("need", "decoy_text", "held"):
                target = self.rng.choice(self.non_clients)
                g["ma_target"] = target
                self.add_event(
                    up,
                    "STRATEGIC_REVIEW",
                    rand_date(self.rng, *recent),
                    f"{g['name']} said to be exploring acquisition of {self.entities[target]['name']}",
                    "News",
                    target,
                    self.entities[target]["country"],
                    g["revenue"] * self.rng.uniform(0.05, 0.2),
                )
            # Trade finance: new subsidiary in an emerging market.
            if st["TRADE_FIN"] in ("need", "held", "decoy_sub", "decoy_struct"):
                country = self.rng.choice(EMERGING)
                parent = next(
                    (
                        e
                        for e in self.group_entities[gid]
                        if self.entities[e]["role"] == "Regional Holding"
                    ),
                    up,
                )
                cname = next(c[1] for c in COUNTRIES if c[0] == country)
                inc = rand_date(
                    self.rng, AS_OF - timedelta(days=300), AS_OF - timedelta(days=60)
                )
                new_sub = self.add_entity(
                    f"{g['name']} ({cname}) Manufacturing {LEGAL_SUFFIX[country]}",
                    country,
                    "Operating Subsidiary",
                    g["industry"],
                    gid,
                    parent,
                    g["revenue"] * 0.01,
                    incorporated=inc,
                )
                self.add_event(
                    new_sub,
                    "NEW_MARKET_ENTRY",
                    inc,
                    f"{g['name']} opens manufacturing subsidiary in {cname}",
                    "Filing",
                    None,
                    country,
                    g["revenue"] * 0.01,
                )
            # Call-report text. Each note has a plain variant and a paraphrase, so
            # a keyword match catches some and only real reading catches all.
            for need, state in st.items():
                variants = CALL_REPORT_NOTES.get((need, state))
                if variants:
                    g["notes"].append((self.rng.choice(variants), need))

    def build_call_reports(self) -> None:
        routine = [
            (
                "Annual relationship review",
                "Reviewed the relationship and service quality. Client satisfied with cash management service levels.",
            ),
            (
                "Credit facility check-in",
                "Discussed RCF utilisation and covenant headroom; no issues raised.",
            ),
            (
                "Market update lunch",
                "Shared macro and rates outlook. Client interested in our research on tariffs.",
            ),
            (
                "Service issue follow-up",
                "Followed up on a delayed payment file; operations confirmed the fix.",
            ),
            (
                "Strategy discussion",
                "Management walked through the three-year plan focused on margin improvement.",
            ),
        ]
        start = AS_OF - timedelta(days=540)
        for gid, g in self.groups.items():
            contacts = list(g["contacts"].values())
            n = self.rng.randint(5, 12) if g["complex"] else self.rng.randint(3, 6)
            reports: list[tuple[date, str, str, str | None]] = []
            for _ in range(n):
                subj, text = self.rng.choice(routine)
                reports.append(
                    (
                        rand_date(self.rng, start, AS_OF - timedelta(days=10)),
                        subj,
                        text,
                        None,
                    )
                )
            for text, topic in g["notes"]:
                reports.append(
                    (
                        rand_date(
                            self.rng,
                            AS_OF - timedelta(days=150),
                            AS_OF - timedelta(days=3),
                        ),
                        f"{topic} discussion",
                        text,
                        "Follow up with product partner.",
                    )
                )
            reports.sort()
            for when, subj, text, nxt in reports:
                self.db.add(
                    "crm.call_report",
                    call_report_id=self.next_id("CRP"),
                    client_group_id=gid,
                    legal_entity_id=g["up"],
                    banker_id=g["rm"],
                    contact_id=self.rng.choice(contacts),
                    meeting_date=when,
                    meeting_type=self.rng.choice(["Meeting", "Call", "Video call"]),
                    subject=subj,
                    notes=text,
                    next_steps=nxt,
                )
            g["latest_call_report"] = reports[-1]

    # -- pipeline (today's opportunity identification) -----------------------

    def build_pipeline(self) -> None:
        open_stages = ["Identified", "Qualified", "Proposal"]
        for gid, g in self.groups.items():
            st = self.states[gid]
            for need, s in st.items():
                if s in ("need", "hidden_need", "latent") and self.rng.random() < 0.35:
                    self._add_opp(gid, g, need, self.rng.choice(open_stages))
                if need == "MA_ADVISORY" and s == "held":
                    self._add_opp(gid, g, need, "Mandated")
            # Banker-sourced ideas that don't match a real need.
            for _ in range(self.rng.randint(0, 2)):
                product = self.rng.choice(
                    [
                        "ECM",
                        "SYND_LOAN",
                        "COMMOD_HEDGE",
                        "PAYABLES",
                        "LIQ_POOL",
                        "FX_HEDGE",
                    ]
                )
                if st.get(product) in ("need", "hidden_need", "latent"):
                    continue
                self._add_opp(gid, g, product, self.rng.choice(open_stages))
            # Closed history.
            for _ in range(self.rng.randint(1, 3)):
                product = self.rng.choice([p[0] for p in PRODUCTS])
                stage = self.rng.choice(["Won", "Lost"])
                created = rand_date(self.rng, date(2023, 1, 1), date(2025, 6, 30))
                self.db.add(
                    "pipeline.opportunity",
                    opportunity_id=self.next_id("OP"),
                    client_group_id=gid,
                    legal_entity_id=g["up"],
                    product_code=product,
                    owner_banker_id=g["rm"],
                    origination_source="Banker",
                    stage=stage,
                    expected_revenue_usd=round(self.rng.uniform(2e5, 4e6), 2),
                    created_date=created,
                    closed_date=created + timedelta(days=self.rng.randint(30, 200)),
                    loss_reason="Price" if stage == "Lost" else None,
                )

    def _add_opp(self, gid: str, g: dict[str, Any], product: str, stage: str) -> None:
        self.db.add(
            "pipeline.opportunity",
            opportunity_id=self.next_id("OP"),
            client_group_id=gid,
            legal_entity_id=g["up"],
            product_code=product,
            owner_banker_id=g["rm"],
            origination_source="Banker",
            stage=stage,
            expected_revenue_usd=round(self.rng.uniform(2e5, 5e6), 2),
            created_date=rand_date(
                self.rng, AS_OF - timedelta(days=200), AS_OF - timedelta(days=5)
            ),
            closed_date=None,
            loss_reason=None,
        )

    # -- experiment 2: historical events -> opportunities --------------------

    def _held_at(self, gid: str, product: str, when: date) -> bool:
        ents = set(self.group_entities[gid])
        return any(
            h["entity"] in ents
            and h["product"] == product
            and h["start"] <= when
            and (h["end"] is None or h["end"] > when)
            for h in self.holdings
        )

    def _footprint_at(self, gid: str, when: date) -> set[str]:
        return {
            self.entities[e]["country"]
            for e in self.group_entities[gid]
            if self.entities[e]["incorporated"] <= when
        }

    def build_historical_events(self, n_events: int = 40) -> None:
        playbook = {
            "ACQUISITION_ANNOUNCED": [
                "MA_ADVISORY",
                "ACQ_FIN",
                "FX_HEDGE",
                "CASH_MGMT",
                "TRADE_FIN",
            ],
            "NEW_MARKET_ENTRY": ["CASH_MGMT", "TRADE_FIN", "FX_HEDGE", "PAYABLES"],
            "BOND_MATURITY_ANNOUNCED": ["DCM_BOND", "SYND_LOAN", "IRS"],
            "CREDIT_RATING_DOWNGRADE": ["RCF", "SYND_LOAN", "DCM_BOND"],
            "DIVESTITURE": ["MA_ADVISORY", "LIQ_POOL", "DCM_BOND"],
            "CAPEX_PROGRAM": ["SYND_LOAN", "TRADE_FIN", "COMMOD_HEDGE", "IRS"],
            "SUBSIDIARY_IPO_PLANNED": ["ECM", "MA_ADVISORY"],
            "CFO_CHANGE": [],
        }
        type_weights = [8, 7, 6, 4, 4, 5, 3, 3]
        events_truth: list[dict[str, Any]] = []
        group_ids = list(self.groups)
        for _ in range(n_events):
            gid = self.rng.choice(group_ids)
            g = self.groups[gid]
            etype = self.rng.choices(list(playbook), weights=type_weights)[0]
            when = rand_date(self.rng, date(2024, 1, 15), date(2025, 12, 15))
            footprint = self._footprint_at(gid, when)
            hq_ccy = CCY[g["hq"]]
            related = None
            country = None
            amount = None
            entity = g["up"]
            context: dict[str, Any] = {}
            if etype == "ACQUISITION_ANNOUNCED":
                related = self.rng.choice(self.non_clients)
                country = self.entities[related]["country"]
                amount = g["revenue"] * self.rng.uniform(0.03, 0.3)
                headline = (
                    f"{g['name']} agrees to acquire {self.entities[related]['name']}"
                )
                context = {
                    "cross_border": CCY[country] != hq_ccy,
                    "new_country": country not in footprint,
                    "large": amount >= g["revenue"] * 0.12,
                }
            elif etype == "NEW_MARKET_ENTRY":
                options = [c for c in EMERGING if c not in footprint] or EMERGING
                country = self.rng.choice(options)
                cname = next(c[1] for c in COUNTRIES if c[0] == country)
                headline = f"{g['name']} announces entry into {cname}"
                amount = g["revenue"] * 0.01
                context = {"cross_border": CCY[country] != hq_ccy, "new_country": True}
            elif etype == "BOND_MATURITY_ANNOUNCED":
                amount = g["revenue"] * self.rng.uniform(0.03, 0.07)
                headline = f"{g['name']} flags refinancing of bond maturing next year"
                context = {"investment_grade": not g["rating"].startswith("BB")}
            elif etype == "CREDIT_RATING_DOWNGRADE":
                headline = f"Rating agency downgrades {g['name']} by one notch"
            elif etype == "DIVESTITURE":
                related = self.rng.choice(self.non_clients)
                amount = g["revenue"] * self.rng.uniform(0.02, 0.1)
                headline = f"{g['name']} to sell non-core division to {self.entities[related]['name']}"
                context = {"multi_country": len(footprint) >= 3}
            elif etype == "CAPEX_PROGRAM":
                amount = g["revenue"] * self.rng.uniform(0.05, 0.15)
                headline = (
                    f"{g['name']} unveils multi-year capacity expansion programme"
                )
                context = {
                    "commodity_intensive": g["industry"]
                    in ("METL", "ENER", "CHEM", "AUTO", "FOOD")
                }
            elif etype == "SUBSIDIARY_IPO_PLANNED":
                subs = [
                    e
                    for e in self.group_entities[gid]
                    if self.entities[e]["role"] == "Operating Subsidiary"
                ]
                entity = self.rng.choice(subs) if subs else g["up"]
                headline = (
                    f"{g['name']} considering IPO of {self.entities[entity]['name']}"
                )
                amount = g["revenue"] * 0.05
            else:
                headline = f"{g['name']} appoints new Chief Financial Officer"
            evid = self.add_event(
                entity,
                etype,
                when,
                headline,
                self.rng.choice(["News", "Filing"]),
                related,
                country,
                amount,
            )
            outcomes: dict[str, bool] = {}
            for product in playbook[etype]:
                likely = self._event_product_likely(etype, product, gid, when, context)
                p = 0.75 if likely else 0.12
                materialised = self.rng.random() < p
                outcomes[product] = materialised
                if materialised:
                    self._record_event_deal(
                        gid, g, entity, product, when, amount, related, etype
                    )
            events_truth.append(
                {
                    "event_id": evid,
                    "client_group_id": gid,
                    "event_type": etype,
                    "event_date": when.isoformat(),
                    "headline": headline,
                    "playbook_products": playbook[etype],
                    "materialised_products": sorted(
                        p for p, ok in outcomes.items() if ok
                    ),
                }
            )
        self.truth["experiment_2_event_to_opportunity"] = {
            "description": (
                "Historical corporate events (2024-2025) and which GB/TB/Markets products "
                "were actually transacted by the client (with us or a competitor) within "
                "9 months. A predictor may only use data dated on or before event_date."
            ),
            "outcome_window_days": 270,
            "events": events_truth,
        }

    def _event_product_likely(
        self, etype: str, product: str, gid: str, when: date, ctx: dict[str, Any]
    ) -> bool:
        held = self._held_at(gid, product, when)
        if etype == "ACQUISITION_ANNOUNCED":
            return {
                "MA_ADVISORY": True,
                "ACQ_FIN": ctx["large"],
                "FX_HEDGE": ctx["cross_border"] and not held,
                "CASH_MGMT": ctx["new_country"],
                "TRADE_FIN": ctx["new_country"] and not held,
            }[product]
        if etype == "NEW_MARKET_ENTRY":
            return {
                "CASH_MGMT": True,
                "TRADE_FIN": not held,
                "FX_HEDGE": ctx["cross_border"] and not held,
                "PAYABLES": False,
            }[product]
        if etype == "BOND_MATURITY_ANNOUNCED":
            return {
                "DCM_BOND": ctx["investment_grade"],
                "SYND_LOAN": not ctx["investment_grade"],
                "IRS": not held,
            }[product]
        if etype == "CREDIT_RATING_DOWNGRADE":
            return {"RCF": True, "SYND_LOAN": True, "DCM_BOND": False}[product]
        if etype == "DIVESTITURE":
            return {
                "MA_ADVISORY": True,
                "LIQ_POOL": ctx["multi_country"] and not held,
                "DCM_BOND": False,
            }[product]
        if etype == "CAPEX_PROGRAM":
            return {
                "SYND_LOAN": True,
                "TRADE_FIN": False,
                "COMMOD_HEDGE": ctx["commodity_intensive"] and not held,
                "IRS": not held,
            }[product]
        if etype == "SUBSIDIARY_IPO_PLANNED":
            return {"ECM": True, "MA_ADVISORY": False}[product]
        return False

    def _record_event_deal(
        self,
        gid: str,
        g: dict[str, Any],
        entity: str,
        product: str,
        when: date,
        amount: float | None,
        related: str | None,
        etype: str,
    ) -> None:
        closed = when + timedelta(days=self.rng.randint(30, 260))
        ongoing = product in ONGOING_PRODUCTS
        # Keep experiment-1 consistent: an ongoing product we won would still be
        # held today, which would contradict a "not held" state.
        state = self.states[gid].get(product)
        if ongoing and state not in (None, "held", "decoy_sub"):
            won = False
        else:
            won = self.rng.random() < 0.55
        size = amount or g["revenue"] * 0.02
        deal_id = self.next_id("DL")
        self.db.add(
            "deals.deal",
            deal_id=deal_id,
            deal_name=f"{g['name']} - {PRODUCT_NAME[product]} ({etype.replace('_', ' ').lower()})",
            client_group_id=gid,
            legal_entity_id=entity,
            product_code=product,
            announced_date=when + timedelta(days=self.rng.randint(5, 25)),
            closed_date=closed if closed <= AS_OF else None,
            deal_size_usd=round(size, 2),
            outcome="Executed" if won else "Lost to competitor",
            our_role=self._role_for(product) if won else "None",
            winning_bank_name=BANK_NAME if won else self.rng.choice(COMPETITOR_BANKS),
            our_fee_usd=round(size * self.rng.uniform(0.001, 0.006), 2) if won else 0.0,
        )
        if related and product in ("MA_ADVISORY", "ACQ_FIN"):
            self.db.add(
                "deals.deal_party",
                deal_party_id=self.next_id("DP"),
                deal_id=deal_id,
                legal_entity_id=related,
                party_role="Target" if etype == "ACQUISITION_ANNOUNCED" else "Buyer",
            )
        if won and ongoing and not self._held_at(gid, product, AS_OF):
            self.add_holding(entity, product, closed, size)

    @staticmethod
    def _role_for(product: str) -> str:
        return {
            "MA_ADVISORY": "Sole advisor",
            "ACQ_FIN": "Lead arranger",
            "SYND_LOAN": "Lead arranger",
            "DCM_BOND": "Bookrunner",
            "ECM": "Bookrunner",
        }.get(product, "Provider")

    def build_background_deals(self) -> None:
        """Older executed deals so 'similar deals for related clients' has history."""
        for gid, g in self.groups.items():
            for _ in range(self.rng.randint(1, 3)):
                product = self.rng.choice(
                    ["MA_ADVISORY", "DCM_BOND", "SYND_LOAN", "ACQ_FIN", "ECM"]
                )
                ann = rand_date(self.rng, date(2021, 1, 1), date(2023, 12, 31))
                size = g["revenue"] * self.rng.uniform(0.02, 0.1)
                won = self.rng.random() < 0.6
                self.db.add(
                    "deals.deal",
                    deal_id=self.next_id("DL"),
                    deal_name=f"{g['name']} - {PRODUCT_NAME[product]} {ann.year}",
                    client_group_id=gid,
                    legal_entity_id=g["up"],
                    product_code=product,
                    announced_date=ann,
                    closed_date=ann + timedelta(days=self.rng.randint(40, 200)),
                    deal_size_usd=round(size, 2),
                    outcome="Executed" if won else "Lost to competitor",
                    our_role=self._role_for(product) if won else "None",
                    winning_bank_name=BANK_NAME
                    if won
                    else self.rng.choice(COMPETITOR_BANKS),
                    our_fee_usd=round(size * self.rng.uniform(0.001, 0.006), 2)
                    if won
                    else 0.0,
                )

    # -- experiment 3: planted multi-hop connections -------------------------

    def build_connections(self) -> None:
        complex_groups = [gid for gid, g in self.groups.items() if g["complex"]]
        connections: list[dict[str, Any]] = []
        kinds = [
            "supplier",
            "former_executive",
            "board_interlock",
            "joint_venture",
            "deal_counterparty",
        ]
        used_b: set[str] = set()
        for i, gid in enumerate(complex_groups):
            g = self.groups[gid]
            kind = kinds[i % len(kinds)]
            # B must not already be a regular supplier, or the planted path is not the only one.
            b = self.rng.choice(
                [
                    e
                    for e in self.non_clients
                    if e not in used_b and e not in g["suppliers"]
                ]
            )
            used_b.add(b)
            bname = self.entities[b]["name"]
            subs = [
                e
                for e in self.group_entities[gid]
                if self.entities[e]["role"] == "Operating Subsidiary"
                and e in g["accounts"]
                and self.entities[e]["incorporated"] < date(2017, 1, 1)
            ]
            via: list[str] = []
            if kind == "supplier":
                # A deep subsidiary pays B heavily; B is not in the group's top-level supplier list.
                sub = max(subs, key=lambda e: self._depth(e)) if subs else g["up"]
                acc = g["accounts"].get(sub) or next(iter(g["accounts"].values()))
                ent = self.entities[sub]
                for m in months_back(12):
                    self.db.add(
                        "payments.payment_flow_monthly",
                        flow_id=self.next_id("PF"),
                        account_id=acc,
                        legal_entity_id=sub,
                        counterparty_entity_id=b,
                        counterparty_name=bname,
                        flow_month=m,
                        direction="Outbound",
                        payment_purpose="Supplier",
                        currency_code=CCY[ent["country"]],
                        counterparty_country_code=self.entities[b]["country"],
                        transaction_count=self.rng.randint(20, 60),
                        amount_usd=round(self.rng.uniform(2e6, 4e6), 2),
                    )
                via = [sub]
                summary = f"{self.entities[sub]['name']} (a subsidiary of {g['name']}) pays {bname} as a major supplier"
            elif kind == "former_executive":
                cid = self.add_contact()
                sub = self.rng.choice(subs) if subs else g["up"]
                self.add_role(
                    cid,
                    sub,
                    "Chief Financial Officer",
                    date(2017, 4, 1),
                    date(2024, 9, 30),
                )
                self.add_role(cid, b, "Chief Financial Officer", date(2024, 11, 1))
                # Our bankers met this person while they were at the client.
                self.db.add(
                    "crm.call_report",
                    call_report_id=self.next_id("CRP"),
                    client_group_id=gid,
                    legal_entity_id=sub,
                    banker_id=g["rm"],
                    contact_id=cid,
                    meeting_date=date(2023, 10, 12),
                    meeting_type="Meeting",
                    subject="Subsidiary funding review",
                    notes="Reviewed local funding lines with the subsidiary CFO.",
                    next_steps=None,
                )
                via = [sub, cid]
                summary = (
                    f"{self.contacts[cid]['name']} was CFO of {self.entities[sub]['name']} "
                    f"({g['name']} group) until 2024 and is now CFO of {bname}"
                )
            elif kind == "board_interlock":
                cid = self.add_contact()
                self.add_role(
                    cid,
                    g["up"],
                    "Independent Non-Executive Director",
                    date(2020, 6, 1),
                    board=True,
                )
                self.add_role(
                    cid, b, "Non-Executive Chair", date(2022, 1, 1), board=True
                )
                via = [cid]
                summary = f"{self.contacts[cid]['name']} sits on the boards of {self.entities[g['up']]['name']} and {bname}"
            elif kind == "joint_venture":
                sub = self.rng.choice(subs) if subs else g["up"]
                country = self.entities[sub]["country"]
                jv = self.add_entity(
                    f"{g['name']}-{bname.split()[0]} Joint Venture {LEGAL_SUFFIX[country]}",
                    country,
                    "Joint Venture",
                    g["industry"],
                    gid,
                    sub,
                    g["revenue"] * 0.005,
                    incorporated=date(2022, 5, 1),
                    pct=50.0,
                )
                self.add_ownership(b, jv, 50.0, date(2022, 5, 1))
                via = [sub, jv]
                summary = f"{self.entities[sub]['name']} and {bname} each own 50% of {self.entities[jv]['name']}"
            else:  # deal_counterparty
                deal_id = self.next_id("DL")
                self.db.add(
                    "deals.deal",
                    deal_id=deal_id,
                    deal_name=f"{g['name']} - minority stake in {bname}",
                    client_group_id=gid,
                    legal_entity_id=g["up"],
                    product_code="MA_ADVISORY",
                    announced_date=date(2023, 2, 14),
                    closed_date=date(2023, 7, 3),
                    deal_size_usd=round(g["revenue"] * 0.02, 2),
                    outcome="Executed",
                    our_role="Sole advisor",
                    winning_bank_name=BANK_NAME,
                    our_fee_usd=round(g["revenue"] * 0.02 * 0.004, 2),
                )
                self.db.add(
                    "deals.deal_party",
                    deal_party_id=self.next_id("DP"),
                    deal_id=deal_id,
                    legal_entity_id=b,
                    party_role="Target",
                )
                self.add_ownership(g["up"], b, 20.0, date(2023, 7, 3))
                via = [deal_id]
                self.deal_names[deal_id] = f"{g['name']} - minority stake in {bname}"
                summary = (
                    f"We advised {g['name']} on buying a 20% stake in {bname} in 2023"
                )
            connections.append(
                {
                    "client_group_id": gid,
                    "client_group_name": g["name"],
                    "company_entity_id": b,
                    "company_name": bname,
                    "connection_type": kind,
                    "via": via,
                    "via_names": [self._name_of(v) for v in via]
                    + (["20%"] if kind == "deal_counterparty" else []),
                    "summary": summary,
                }
            )
        self.truth["experiment_3_relationship_intelligence"] = {
            "description": "Planted multi-hop connections between complex client groups and other companies.",
            "complex_client_groups": complex_groups,
            "connections": connections,
        }

    def _depth(self, eid: str) -> int:
        d = 0
        while self.entities[eid]["parent"]:
            eid = self.entities[eid]["parent"]
            d += 1
        return d

    def _name_of(self, ref: str) -> str:
        if ref in self.entities:
            return self.entities[ref]["name"]
        if ref in self.contacts:
            return self.contacts[ref]["name"]
        return self.deal_names.get(ref, ref)

    # -- answer keys & questions ---------------------------------------------

    def build_experiment_1_truth(self) -> None:
        focus = [gid for gid in self.groups][:25]
        needs = [
            {
                "client_group_id": gid,
                "group_name": self.groups[gid]["name"],
                "product_code": need,
                "state": s,
            }
            for gid in focus
            for need, s in self.states[gid].items()
            if s in ("need", "hidden_need", "latent")
        ]
        self.truth["experiment_1_cross_sell"] = {
            "description": (
                "True next-best-action needs per focus client group. 'need' has structured "
                "signals across silos, 'hidden_need' only shows in call-report text, 'latent' "
                "has no observable signal (no method should find it)."
            ),
            "focus_client_groups": focus,
            "true_needs": needs,
            "all_states": {gid: self.states[gid] for gid in focus},
        }

    def build_questions(self) -> None:
        q = self.questions
        gids = list(self.groups)
        g0 = self.groups[gids[0]]
        focus = self.truth["experiment_1_cross_sell"]["focus_client_groups"]
        g1_id = max(
            focus,
            key=lambda gid: sum(
                s in ("need", "hidden_need") for s in self.states[gid].values()
            ),
        )
        g1 = self.groups[g1_id]
        g_simple = self.groups[gids[20]]

        q.append(
            {
                "id": "Q01",
                "question": f"Find the latest call report for {g0['name']}.",
                "table_row": "Find the latest call report",
                "best_technology": "Search / vector RAG",
                "experiment": None,
                "answer_type": "row",
                "gold_sql": (
                    "SELECT cr.meeting_date, cr.subject, cr.notes FROM crm.call_report cr "
                    "JOIN crm.client_group g ON g.client_group_id = cr.client_group_id "
                    f"WHERE g.group_name = '{g0['name']}' ORDER BY cr.meeting_date DESC LIMIT 1"
                ),
                "check": {"contains_any_column": "meeting_date"},
            }
        )
        q.append(
            {
                "id": "Q02",
                "question": "Summarise this credit paper.",
                "table_row": "Summarise this credit paper",
                "best_technology": "LLM + RAG",
                "experiment": None,
                "answer_type": "out_of_scope",
                "gold_sql": None,
                "check": {
                    "note": (
                        "No credit papers in the structured data on purpose: this belongs to "
                        "document RAG. Auto-Ontology should say it cannot answer from the data."
                    )
                },
            }
        )
        q.append(
            {
                "id": "Q03",
                "question": f"What was {g_simple['name']}'s revenue in fiscal year 2025?",
                "table_row": "What's Client X's revenue?",
                "best_technology": "SQL / semantic layer",
                "experiment": None,
                "answer_type": "scalar",
                "gold_sql": (
                    "SELECT f.revenue_usd FROM wallet.client_financials f "
                    "JOIN crm.client_group g ON g.ultimate_parent_entity_id = f.legal_entity_id "
                    f"WHERE g.group_name = '{g_simple['name']}' AND f.fiscal_year = 2025"
                ),
                "check": {"column": "revenue_usd", "tolerance_pct": 1},
            }
        )
        q.append(
            {
                "id": "Q04",
                "question": (
                    f"What products does {g0['name']} have with us, across all of its legal "
                    "entities including indirect subsidiaries?"
                ),
                "table_row": "What products does Client X have?",
                "best_technology": "SQL / graph",
                "experiment": 3,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT DISTINCT ph.product_code FROM analytics.group_entity_hierarchy h "
                    "JOIN crm.client_group g ON g.client_group_id = h.client_group_id "
                    "JOIN products.product_holding ph ON ph.legal_entity_id = h.legal_entity_id "
                    f"WHERE g.group_name = '{g0['name']}' AND ph.end_date IS NULL ORDER BY 1"
                ),
                "check": {"key_column": "product_code"},
            }
        )
        q.append(
            {
                "id": "Q05",
                "question": (
                    f"As of {AS_OF:%d %B %Y}, what opportunity is implied by {g1['name']}'s "
                    "subsidiaries, payment flows, wallet and recent events?"
                ),
                "table_row": "What opportunity is implied by Client X's subsidiaries, flows, wallet and recent events?",
                "best_technology": "Graph + analytics + LLM",
                "experiment": 1,
                "answer_type": "products",
                "gold_sql": None,
                "check": {
                    "expected_products": sorted(
                        n
                        for n, s in self.states[g1_id].items()
                        if s in ("need", "hidden_need")
                    ),
                    "note": "Scored against the experiment-1 answer key; latent needs excluded.",
                },
            }
        )
        conns = self.truth["experiment_3_relationship_intelligence"]["connections"]
        for i, c in enumerate(conns[:5]):
            q.append(
                {
                    "id": f"Q06{chr(ord('a') + i)}",
                    "question": f"How are {c['client_group_name']} and {c['company_name']} connected?",
                    "table_row": "How are Client A and Company B connected?",
                    "best_technology": "Graph",
                    "experiment": 3,
                    "answer_type": "path",
                    "gold_sql": None,
                    "check": {
                        "must_mention_any": c["via_names"],
                        "connection_type": c["connection_type"],
                    },
                }
            )
        g_rel = self.groups[gids[4]]
        q.append(
            {
                "id": "Q07",
                "question": (
                    f"What similar deals have we executed for clients in the same industry as "
                    f"{g_rel['name']}?"
                ),
                "table_row": "What similar deals have we executed for related clients?",
                "best_technology": "GraphRAG",
                "experiment": 3,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT d.deal_name FROM deals.deal d "
                    "JOIN crm.client_group g ON g.client_group_id = d.client_group_id "
                    "JOIN crm.client_group me ON me.industry_code = g.industry_code "
                    f"WHERE me.group_name = '{g_rel['name']}' AND g.client_group_id <> me.client_group_id "
                    "AND d.outcome = 'Executed' ORDER BY d.announced_date DESC"
                ),
                "check": {"key_column": "deal_name"},
            }
        )
        ent_group = {e: gid for gid, ents in self.group_entities.items() for e in ents}
        recent_by_rm: dict[str, int] = defaultdict(int)
        for ev in self.event_log:
            gid = ent_group.get(ev["entity"])
            if gid and ev["date"] > AS_OF - timedelta(days=90):
                recent_by_rm[self.groups[gid]["rm"]] += 1
        rm = (
            max(recent_by_rm, key=lambda b: recent_by_rm[b])
            if recent_by_rm
            else g0["rm"]
        )
        q.append(
            {
                "id": "Q08",
                "question": (
                    f"I am {self.bankers[rm]['name']}. What changed across my portfolio in the 90 "
                    f"days to {AS_OF:%d %B %Y} and what should I do?"
                ),
                "table_row": "What changed across my portfolio and what should I do?",
                "best_technology": "Graph + analytics + agent",
                "experiment": 2,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT e.headline FROM events.corporate_event e "
                    "JOIN analytics.group_entity_hierarchy h ON h.legal_entity_id = e.legal_entity_id "
                    "JOIN crm.coverage_assignment ca ON ca.client_group_id = h.client_group_id AND ca.end_date IS NULL "
                    "JOIN crm.banker b ON b.banker_id = ca.banker_id "
                    f"WHERE b.banker_name = '{self.bankers[rm]['name']}' "
                    f"AND e.event_date > DATE '{AS_OF.isoformat()}' - 90 ORDER BY e.event_date DESC"
                ),
                "check": {"key_column": "headline"},
            }
        )
        # Multi-hop questions the existing Client Advisor cannot reliably answer.
        g_deep = self.groups[gids[1]]
        q.append(
            {
                "id": "Q09",
                "question": (
                    f"List every legal entity in the {g_deep['name']} group, including indirect "
                    "subsidiaries and joint ventures it controls, with country."
                ),
                "table_row": None,
                "best_technology": "Graph",
                "experiment": 3,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT e.legal_name, e.country_code FROM analytics.group_entity_hierarchy h "
                    "JOIN crm.client_group g ON g.client_group_id = h.client_group_id "
                    "JOIN crm.legal_entity e ON e.legal_entity_id = h.legal_entity_id "
                    f"WHERE g.group_name = '{g_deep['name']}' ORDER BY h.depth, e.legal_name"
                ),
                "check": {"key_column": "legal_name"},
            }
        )
        q.append(
            {
                "id": "Q10",
                "question": (
                    f"Which operating subsidiaries of {g_deep['name']} have no product with us?"
                ),
                "table_row": None,
                "best_technology": "Graph",
                "experiment": 3,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT e.legal_name FROM analytics.group_entity_hierarchy h "
                    "JOIN crm.client_group g ON g.client_group_id = h.client_group_id "
                    "JOIN crm.legal_entity e ON e.legal_entity_id = h.legal_entity_id "
                    f"WHERE g.group_name = '{g_deep['name']}' AND e.entity_role = 'Operating Subsidiary' "
                    "AND NOT EXISTS (SELECT 1 FROM products.product_holding ph "
                    "WHERE ph.legal_entity_id = e.legal_entity_id AND ph.end_date IS NULL) ORDER BY 1"
                ),
                "check": {"key_column": "legal_name"},
            }
        )
        fe = next(c for c in conns if c["connection_type"] == "former_executive")
        q.append(
            {
                "id": "Q11",
                "question": (
                    f"Which of our bankers has met the current CFO of {fe['company_name']}, and in "
                    "what capacity?"
                ),
                "table_row": None,
                "best_technology": "Graph",
                "experiment": 3,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT DISTINCT b.banker_name FROM crm.contact_role cur "
                    "JOIN crm.legal_entity e ON e.legal_entity_id = cur.legal_entity_id "
                    "JOIN crm.call_report cr ON cr.contact_id = cur.contact_id "
                    "JOIN crm.banker b ON b.banker_id = cr.banker_id "
                    f"WHERE e.legal_name = '{fe['company_name']}' AND cur.job_title = 'Chief Financial Officer' "
                    "AND cur.end_date IS NULL"
                ),
                "check": {"key_column": "banker_name"},
            }
        )
        q.append(
            {
                "id": "Q12",
                "question": (
                    f"Which client groups have a bond maturing in the 12 months after {AS_OF:%d %B %Y} "
                    "where we were not bookrunner and our FY2025 Capital Markets wallet share is below 10%?"
                ),
                "table_row": None,
                "best_technology": "Graph + analytics",
                "experiment": 1,
                "answer_type": "set",
                "gold_sql": (
                    "SELECT DISTINCT g.group_name FROM wallet.debt_instrument d "
                    "JOIN analytics.group_entity_hierarchy h ON h.legal_entity_id = d.legal_entity_id "
                    "JOIN crm.client_group g ON g.client_group_id = h.client_group_id "
                    "JOIN wallet.wallet_estimate w ON w.client_group_id = g.client_group_id "
                    "AND w.fiscal_year = 2025 AND w.product_family = 'Capital Markets' "
                    "WHERE d.instrument_type = 'Bond' AND d.our_role <> 'Bookrunner' "
                    f"AND d.maturity_date BETWEEN DATE '{AS_OF.isoformat()}' AND DATE '{AS_OF.isoformat()}' + 365 "
                    "AND w.our_revenue_usd / NULLIF(w.estimated_wallet_usd, 0) < 0.10 ORDER BY 1"
                ),
                "check": {"key_column": "group_name"},
            }
        )

    # -- output --------------------------------------------------------------

    def run(self) -> None:
        self.build_refdata()
        self.build_groups()
        self.build_non_clients()
        self.build_bankers()
        self.build_contacts()
        self.assign_states()
        self.build_holdings()
        self.build_recent_signals()
        self.build_accounts_and_flows()
        self.build_financials_debt_wallet()
        self.build_call_reports()
        self.build_pipeline()
        self.build_historical_events()
        self.build_background_deals()
        self.build_connections()
        self.build_experiment_1_truth()
        self.build_questions()

    def write(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        order = list(self.db.columns)
        # client_group references legal_entity and vice versa: load groups with
        # a NULL parent pointer first, then patch it.
        with (out_dir / "cib_client_intel.sql").open("w", encoding="utf-8") as fh:
            fh.write(
                "-- Synthetic CIB client-intelligence demo data. All names are fictional.\n"
            )
            fh.write(
                f"-- Generated by demos/cib_client_intelligence/generate.py (seed {SEED}).\n"
            )
            fh.write("BEGIN;\n")
            fh.write(DDL)
            for table in order:
                cols = self.db.columns[table]
                rows = self.db.rows.get(table, [])
                if table == "crm.legal_entity":
                    # Parents before children so the self-reference resolves.
                    rows = sorted(rows, key=lambda r: (r[3] is not None, r[0]))
                    rows = self._topo_entities(rows)
                if table == "crm.client_group":
                    rows = [(*r[:2], None, *r[3:]) for r in rows]
                for i in range(0, len(rows), 500):
                    chunk = rows[i : i + 500]
                    values = ",\n".join(
                        "(" + ", ".join(sql_literal(v) for v in row) + ")"
                        for row in chunk
                    )
                    fh.write(
                        f"INSERT INTO {table} ({', '.join(cols)}) VALUES\n{values};\n"
                    )
            for gid, g in self.groups.items():
                fh.write(
                    f"UPDATE crm.client_group SET ultimate_parent_entity_id = '{g['up']}' "
                    f"WHERE client_group_id = '{gid}';\n"
                )
            fh.write(VIEWS)
            fh.write("COMMIT;\nANALYZE;\n")
        (out_dir / "ground_truth.json").write_text(
            json.dumps(self.truth, indent=2) + "\n"
        )
        (out_dir / "questions.json").write_text(
            json.dumps(self.questions, indent=2) + "\n"
        )

    @staticmethod
    def _topo_entities(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
        by_id = {r[0]: r for r in rows}
        done: set[str] = set()
        out: list[tuple[Any, ...]] = []

        def visit(eid: str) -> None:
            if eid in done:
                return
            parent = by_id[eid][3]
            if parent:
                visit(parent)
            done.add(eid)
            out.append(by_id[eid])

        for r in rows:
            visit(r[0])
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    gen = Generator(args.seed)
    gen.run()
    gen.write(args.out)
    total = sum(len(r) for r in gen.db.rows.values())
    print(f"Wrote {total} rows across {len(gen.db.rows)} tables to {args.out}")
    for table in gen.db.columns:
        print(f"  {table:40s} {len(gen.db.rows.get(table, [])):>7d}")


if __name__ == "__main__":
    main()
