# Processing plans

A processing plan is a JSON file on the processing bucket. It lists the tile-months to submit and how far submission
has got. A scheduled feeder Lambda reads the plan and submits the next slice of work to AWS Batch.

The stack runs two plans. Each has its own feeder:

| Plan     | Key (setting)                               | Filled by                          | Output bucket (setting)       |
| -------- | ------------------------------------------- | ---------------------------------- | ----------------------------- |
| Backfill | `plans/backfill.json` (`BACKFILL_PLAN_KEY`) | `scripts/backfill-init`            | `BACKFILL_OUTPUT_BUCKET_NAME` |
| Forward  | `plans/forward.json` (`FORWARD_PLAN_KEY`)   | The month opener Lambda, monthly   | `FORWARD_OUTPUT_BUCKET_NAME`  |

The feeder decides the output bucket. Put work on the plan whose bucket it belongs in.

## Units and segments

A unit of work is one `(tile, month)` pair. It becomes one Batch job.

The plan does not store units. It stores segments. A segment is one month plus a tile list. Unit `i` of a segment is
`(tiles[i], year_month)`. A segment's cursor, `submitted_count`, says how many of its units the feeder has submitted.

There are two kinds of segment:

- **Dense.** No `tiles_key`. The units come from the plan's own tile list. This list is the feeder's
  `BACKFILL_TILE_LIST_KEY` or `FORWARD_TILE_LIST_KEY` setting.
- **Sparse.** Has `tiles_key`. The units come from the tile list at that key on the processing bucket.

Cursors are positions in a tile list. A tile list must not change while a segment indexes into it. The feeder enforces
this for dense segments. `plan_version` holds the sha256 of the plan tile list, and the feeder refuses to run when the
list's current digest differs. Sparse segments point at their own copy of a list, so the feeder does not check them.

## File format

```json
{
  "plan_version": "sha256:3f9a...",
  "tile_list_source": "s3://hls-composites-processing-dev/tiles/backfill.txt",
  "segments": [
    { "year_month": "2016-06", "submitted_count": 5, "total_count": 5 },
    { "year_month": "2016-07", "submitted_count": 2, "total_count": 5 },
    {
      "year_month": "2016-06",
      "submitted_count": 0,
      "total_count": 2,
      "tiles_key": "subsets/2016-06-1765400000.txt",
      "resubmit": true
    },
    {
      "year_month": "2026-06",
      "submitted_count": 0,
      "total_count": 1,
      "tiles_key": "subsets/2026-06-1765400000.txt",
      "resubmit": true
    }
  ]
}
```

| Field              | Meaning                                                                       |
| ------------------ | ----------------------------------------------------------------------------- |
| `plan_version`     | sha256 of the plan tile list, as `sha256:<hex>`                               |
| `tile_list_source` | Where the plan tile list came from. Free text, for provenance only            |
| `year_month`       | The segment's month, as `YYYY-MM`                                             |
| `submitted_count`  | Units submitted so far. The next unit is `tiles[submitted_count]`             |
| `total_count`      | Units in the segment. Must equal the length of its tile list                  |
| `tiles_key`        | Optional. Key of the segment's own tile list. Makes the segment sparse        |
| `resubmit`         | Optional, default `false`. Submit each unit as its entity's next attempt      |

A tile list is a text file with one MGRS tile id per line. Blank lines are ignored.

The file is indented so it can be edited by hand. Prefer `scripts/backfill-rewind` for edits. Every write is
conditional on the ETag the plan was read at, so a write that races a feeder tick fails instead of losing the tick.

## How the feeder submits

Each tick does these steps (`src/backfill_feeder/handler.py`):

1. Skip the tick if the job queue holds `*_MAX_ACTIVE_JOBS` or more active jobs.
2. Find the first segment with `submitted_count < total_count`. Stop if there is none.
3. Read the segment's tile list. For a dense segment, check the list's digest against `plan_version`.
4. Submit units `submitted_count` up to `submitted_count + submit_count`, capped at `total_count`.
5. Advance `submitted_count` by the number of units that landed, and write the plan back.

A tick works on one segment only. Segments run in plan order. A segment at the end of the plan waits for every segment
ahead of it.

The feeder re-reads the plan on every tick. A segment added to the plan is picked up on the next tick without a deploy.
A feeder with nothing left still ticks. It starts submitting again when a segment is added.

## Attempts and `resubmit`

The job monitor keeps one record per `(entity, attempt)`. The entity id is `<tile>_<YYYY-MM>`.

A unit in an ordinary segment is submitted as attempt 1. A unit in a `resubmit` segment is submitted as its entity's
next attempt, so the re-run gets its own record. The feeder finds the next attempt from the monitor's state pointers.
That costs about six S3 requests per unit, so only segments that re-run earlier work set `resubmit`.

## Where segments come from

| Source                     | Plan                  | Segment kind          | `resubmit` |
| -------------------------- | --------------------- | --------------------- | ---------- |
| `scripts/backfill-init`    | Backfill (or any)     | Dense, one per month  | No         |
| Month opener Lambda        | Forward               | Sparse, one per month | No         |
| `scripts/backfill-gapfill` | Either (`--plan-key`) | Sparse, one month     | Yes        |
| `scripts/backfill-redrive` | Either (`--plan-key`) | Sparse, one per month | Yes        |

### `scripts/backfill-init`

Creates a new plan with one dense segment per month. Upload the tile list first. The tile list defaults to
`tiles/backfill.txt`, the backfill feeder's `BACKFILL_TILE_LIST_KEY`. The script refuses to overwrite an existing plan.

### Month opener

Runs on day `MONTH_OPENER_DAY` of each month and adds the month that just ended to the forward plan. It copies the
live tile list to `tiles/<YYYY-MM>.txt` and adds a sparse segment that points at the copy. The live list then stays
free to change. The opener creates the forward plan if it does not exist. It adds nothing if the plan already has a
segment for the month.

### `scripts/backfill-gapfill`

Re-runs the tiles of one month that never finished. It compares the expected tile list with the `records` table. A
tile is left out if any of its records is `SUCCESS` or `FAILURE_NO_INPUTS`. A tile is also left out if its latest
record is `AWAITING`, because its job is queued or running. The rest go into one sparse segment at the end of the plan.

The expected tile list defaults to `tiles/backfill.txt`. For a forward month, pass the month's copy with
`--tile-list-key tiles/<YYYY-MM>.txt` and the forward plan with `--plan-key`.

### `scripts/backfill-redrive`

Re-runs tile-months whose latest record is in a failure state. The default state is `FAILURE_NONRETRYABLE`. Pass
`--state` to pick others and `--year-month` to limit the months. The script adds one sparse segment per month. Pass
`--to-front` to put them ahead of every other segment.

### Stale `AWAITING` records

The monitor records an event when a job becomes runnable and when it ends. A job waiting in the queue and a running job
both show as `AWAITING`. A lost job also stays `AWAITING`.

Both re-run scripts take `--stale-awaiting-hours N`. With it, a tile whose latest record is `AWAITING` with no event for
`N` hours is re-run too. Before that, the script asks Batch about the job. A job that is still queued or running is
left alone.

### Subset files

Gapfill and redrive write each month's tiles to `subsets/<YYYY-MM>-<unix time>.txt`. Each segment points at its own
file. Do not edit a subset file after its segment exists.

## Editing a plan

`scripts/backfill-rewind` shows a plan and edits one month's segment:

```bash
scripts/backfill-rewind --bucket hls-composites-processing-dev --show
scripts/backfill-rewind --bucket ... --year-month 2016-06 --reset
scripts/backfill-rewind --bucket ... --year-month 2016-06 --set-cursor 5000
scripts/backfill-rewind --bucket ... --year-month 2016-06 --skip
scripts/backfill-rewind --bucket ... --year-month 2016-06 --to-front
```

It refuses to edit a month with more than one segment. Edit those plans by hand.

`--prepend` and `--append` add an unstarted dense segment for a month that the plan does not hold yet. `--prepend`
puts it at the head of the plan, and `--append` puts it at the tail. The segment uses the plan tile list, which
defaults to `tiles/backfill.txt`. Pass `--tile-list-key` for another key. The script refuses if the list digest does not
match `plan_version`.

```bash
scripts/backfill-rewind --bucket ... --year-month 2026-11 --prepend
scripts/backfill-rewind --bucket ... --year-month 2026-11 --append
```
