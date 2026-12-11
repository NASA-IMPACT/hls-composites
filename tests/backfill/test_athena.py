from hls_composites.backfill.athena import fetch_rows


def _row(*values):
    return {"Data": [{} if v is None else {"VarCharValue": v} for v in values]}


class FakePaginator:
    def __init__(self, pages):
        self.pages = pages

    def paginate(self, *, QueryExecutionId):
        yield from self.pages


class FakeAthena:
    def __init__(self, pages):
        self.pages = pages

    def get_paginator(self, name):
        assert name == "get_query_results"
        return FakePaginator(self.pages)


def _page(rows):
    return {
        "ResultSet": {
            "ResultSetMetadata": {"ColumnInfo": [{"Name": "id"}, {"Name": "state"}]},
            "Rows": rows,
        }
    }


def test_fetch_rows_drops_first_page_header_and_keys_by_column():
    athena = FakeAthena(
        [
            _page([_row("id", "state"), _row("14TPN_2016-06", "SUCCESS")]),
            _page([_row("16UEG_2026-06", None)]),
        ]
    )

    rows = fetch_rows(athena, "exec-1")

    assert rows == [
        {"id": "14TPN_2016-06", "state": "SUCCESS"},
        {"id": "16UEG_2026-06", "state": None},
    ]
