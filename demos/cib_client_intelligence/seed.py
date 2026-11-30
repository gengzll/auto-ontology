# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create the ``cib_client_intel`` database and load the generated demo data.

Re-running drops and reloads the demo schemas. Generates the data first if
``generated/cib_client_intel.sql`` does not exist yet.

Usage (against the docker-compose Postgres)::

    docker compose up -d --wait postgres
    POSTGRES_USER=postgres POSTGRES_PASSWORD=<password> \\
        uv run python demos/cib_client_intelligence/seed.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import psycopg
from psycopg import sql

HERE = Path(__file__).resolve().parent
DEFAULT_DB = "cib_client_intel"


def conninfo(dbname: str) -> str:
    return psycopg.conninfo.make_conninfo(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USER", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", ""),
        dbname=dbname,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database", default=DEFAULT_DB)
    parser.add_argument(
        "--sql", type=Path, default=HERE / "generated" / "cib_client_intel.sql"
    )
    args = parser.parse_args()

    if not args.sql.exists():
        subprocess.run([sys.executable, str(HERE / "generate.py")], check=True)

    with psycopg.connect(
        conninfo(os.environ.get("POSTGRES_ADMIN_DB", "postgres")), autocommit=True
    ) as admin:
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", [args.database]
        ).fetchone()
        if not exists:
            admin.execute(
                sql.SQL("CREATE DATABASE {}").format(sql.Identifier(args.database))
            )
            print(f"Created database {args.database}")

    script = args.sql.read_text(encoding="utf-8")
    with psycopg.connect(conninfo(args.database), autocommit=True) as conn:
        # The file manages its own transaction (BEGIN ... COMMIT) and ends with ANALYZE.
        conn.execute(script)  # type: ignore[arg-type]
        counts = conn.execute(
            "SELECT schemaname || '.' || relname, n_live_tup FROM pg_stat_user_tables "
            "ORDER BY schemaname, relname"
        ).fetchall()
    for table, n in counts:
        print(f"  {table:40s} {n:>7d}")
    print(f"Loaded {args.sql.name} into {args.database}")


if __name__ == "__main__":
    main()
