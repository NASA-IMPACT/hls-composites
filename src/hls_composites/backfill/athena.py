"""Running Athena queries against the job monitor's tables."""

from __future__ import annotations

import time
from typing import Any

POLL_SECONDS = 2
"""Seconds between status checks on a running query."""


def run_query(athena: Any, sql: str, database: str, output: str) -> str:
    """Run `sql` to completion and return its execution id.

    Raises SystemExit if the query fails or is cancelled.
    """
    execution = athena.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={"Database": database},
        ResultConfiguration={"OutputLocation": output},
    )["QueryExecutionId"]

    while True:
        status = athena.get_query_execution(QueryExecutionId=execution)[
            "QueryExecution"
        ]["Status"]
        if status["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(POLL_SECONDS)

    if status["State"] != "SUCCEEDED":
        raise SystemExit(
            f"Athena query {status['State']}: {status.get('StateChangeReason')}"
        )
    return execution


def fetch_rows(athena: Any, execution: str) -> list[dict[str, str | None]]:
    """Every result row of a finished query, keyed by column name.

    Values are strings as Athena returns them. A SQL NULL becomes None.
    """
    rows: list[dict[str, str | None]] = []
    columns: list[str] | None = None
    paginator = athena.get_paginator("get_query_results")
    for page in paginator.paginate(QueryExecutionId=execution):
        page_rows = page["ResultSet"]["Rows"]
        if columns is None:
            # The first page repeats the column names as a row.
            columns = [
                info["Name"]
                for info in page["ResultSet"]["ResultSetMetadata"]["ColumnInfo"]
            ]
            page_rows = page_rows[1:]
        for row in page_rows:
            values = [datum.get("VarCharValue") for datum in row["Data"]]
            rows.append(dict(zip(columns, values, strict=True)))
    return rows
