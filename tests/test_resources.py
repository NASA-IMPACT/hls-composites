import dask
import pytest

from hls_composites import resources
from hls_composites.resources import (
    BASELINE_BYTES,
    BLOCK_SIZES,
    ComputePlan,
    block_bytes,
    container_memory_limit,
    default_max_workers,
    plan_compute,
)

MiB = 2**20
GiB = 2**30


def test_block_bytes_scales_linearly_with_granules():
    assert block_bytes(200) == 2 * block_bytes(100)


def test_block_bytes_scales_with_block_area():
    assert block_bytes(10, block_size=256) * 4 == block_bytes(10, block_size=512)


def test_plan_no_limit_uses_largest_block_and_max_threads():
    assert plan_compute(500, memory_limit=None, max_workers=4) == ComputePlan(
        BLOCK_SIZES[0], 4, fits=True
    )


def test_plan_small_stack_keeps_largest_block_and_max_threads():
    assert plan_compute(30, memory_limit=3600 * MiB, max_workers=4) == ComputePlan(
        512, 4, fits=True
    )


@pytest.mark.parametrize(("n_granules", "workers"), [(183, 4), (231, 3)])
def test_plan_deep_stack_shrinks_block_to_keep_threads(n_granules, workers):
    plan = plan_compute(n_granules, memory_limit=3600 * MiB, max_workers=4)

    assert plan == ComputePlan(256, workers, fits=True)
    assert BASELINE_BYTES + workers * block_bytes(n_granules, 256) <= 3600 * MiB


def test_plan_keeps_largest_block_when_it_allows_as_many_threads():
    # Both block sizes fit two threads, so the larger block wins.
    assert plan_compute(30, memory_limit=3600 * MiB, max_workers=2).block_size == 512


def test_plan_never_below_one_thread_on_the_smallest_block():
    assert plan_compute(10_000, memory_limit=1 * GiB, max_workers=4) == ComputePlan(
        BLOCK_SIZES[-1], 1, fits=False
    )


def test_plan_limit_below_baseline_does_not_fit():
    plan = plan_compute(10, memory_limit=BASELINE_BYTES // 2, max_workers=4)
    assert (plan.workers, plan.fits) == (1, False)


def test_plan_more_memory_allows_more_threads():
    small = plan_compute(400, memory_limit=4 * GiB, max_workers=16)
    big = plan_compute(400, memory_limit=16 * GiB, max_workers=16)
    assert big.workers > small.workers


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"memory.max": "3774873600\n"}, 3774873600),
        ({"memory.max": "max\n"}, None),
        ({"memory/memory.limit_in_bytes": "3774873600\n"}, 3774873600),
        # cgroup v1 reports "unlimited" as a page-aligned near-max int64.
        ({"memory/memory.limit_in_bytes": "9223372036854771712\n"}, None),
        ({}, None),
    ],
)
def test_container_memory_limit(tmp_path, files, expected):
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    assert container_memory_limit(cgroup_root=tmp_path) == expected


def test_container_memory_limit_prefers_v2(tmp_path):
    (tmp_path / "memory.max").write_text("100\n")
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.limit_in_bytes").write_text("200\n")
    assert container_memory_limit(cgroup_root=tmp_path) == 100


def test_default_max_workers_from_dask_config():
    with dask.config.set(num_workers=3):
        assert default_max_workers() == 3


def test_default_max_workers_falls_back_to_cpu_count(monkeypatch):
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 6)
    with dask.config.set(num_workers=None):
        assert default_max_workers() == 6
