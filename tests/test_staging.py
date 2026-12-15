import io
import re
import threading
from datetime import date
from pathlib import Path

import pytest
from botocore.exceptions import ClientError, ResponseStreamingError

from hls_composites.bands import FMASK, RED
from hls_composites.composite import asset_url
from hls_composites.models import Granule
from hls_composites.staging import download_granules

L30 = Granule(
    "s3://lp-prod-protected/HLSL30.020/HLS.L30.T14TPN.2015191T170543.v2.0/"
    "HLS.L30.T14TPN.2015191T170543.v2.0",
    "L30",
    date(2015, 7, 10),
)
S30 = Granule(
    "s3://lp-prod-protected/HLSS30.020/HLS.S30.T14TPN.2015200T171006.v2.0/"
    "HLS.S30.T14TPN.2015200T171006.v2.0",
    "S30",
    date(2015, 7, 19),
)
BANDS = [RED, FMASK]


def _split(url: str) -> tuple[str, str]:
    bucket, key = url.removeprefix("s3://").split("/", 1)
    return bucket, key


class _Body(io.BytesIO):
    """A streaming body that can fail partway through, like a dropped socket."""

    def __init__(self, data: bytes, fail: bool):
        super().__init__(data)
        self._fail = fail

    def read(self, size=-1):
        if self._fail:
            raise ResponseStreamingError(error="connection reset")
        return super().read(size)


class _ObjectStore:
    """Serves `get_object` from a dict of `(bucket, key)` -> bytes.

    `stream_failures` makes the first N reads of a key's body fail mid-stream.
    """

    def __init__(self, objects, stream_failures=None):
        self._objects = objects
        self._stream_failures = dict(stream_failures or {})
        self._lock = threading.Lock()
        self.requests: list[dict] = []

    def get_object(self, **kwargs):
        with self._lock:
            self.requests.append(kwargs)
            location = (kwargs["Bucket"], kwargs["Key"])
            remaining = self._stream_failures.get(location, 0)
            if remaining:
                self._stream_failures[location] = remaining - 1
        try:
            data = self._objects[location]
        except KeyError:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "not found"}},
                "GetObject",
            ) from None
        return {"Body": _Body(data, fail=bool(remaining))}


def _store_for(granules, bands, **kwargs) -> _ObjectStore:
    objects = {
        _split(asset_url(g, b)): f"{g.path}|{b.name}".encode()
        for g in granules
        for b in bands
    }
    return _ObjectStore(objects, **kwargs)


def test_local_granules_point_at_a_copy_of_every_band(tmp_path):
    store = _store_for([L30, S30], BANDS)

    local = download_granules(store, [L30, S30], BANDS, tmp_path)

    for remote, copy in zip([L30, S30], local, strict=True):
        for band in BANDS:
            path = Path(asset_url(copy, band))
            assert path.parent == tmp_path
            assert path.read_bytes() == f"{remote.path}|{band.name}".encode()


def test_local_granules_keep_order_satellite_and_date(tmp_path):
    store = _store_for([L30, S30], BANDS)

    local = download_granules(store, [L30, S30], BANDS, tmp_path)

    assert [(g.satellite, g.date) for g in local] == [
        (L30.satellite, L30.date),
        (S30.satellite, S30.date),
    ]


def test_each_band_is_one_requester_pays_get(tmp_path):
    """LP DAAC bills each request, so each file costs exactly one."""
    store = _store_for([L30, S30], BANDS)

    download_granules(store, [L30, S30], BANDS, tmp_path)

    expected = sorted(
        (*_split(asset_url(g, b)), "requester") for g in [L30, S30] for b in BANDS
    )
    assert (
        sorted((r["Bucket"], r["Key"], r["RequestPayer"]) for r in store.requests)
        == expected
    )


def test_a_dropped_stream_is_retried(tmp_path):
    location = _split(asset_url(L30, RED))
    store = _store_for([L30], BANDS, stream_failures={location: 1})

    local = download_granules(store, [L30], BANDS, tmp_path)

    assert Path(asset_url(local[0], RED)).read_bytes() == f"{L30.path}|red".encode()
    assert sum((r["Bucket"], r["Key"]) == location for r in store.requests) == 2


def test_a_stream_that_keeps_failing_fails_naming_the_asset(tmp_path):
    location = _split(asset_url(L30, RED))
    store = _store_for([L30], BANDS, stream_failures={location: 99})

    with pytest.raises(RuntimeError, match=re.escape(asset_url(L30, RED))):
        download_granules(store, [L30], BANDS, tmp_path, max_attempts=3)

    assert sum((r["Bucket"], r["Key"]) == location for r in store.requests) == 3


def test_a_missing_asset_fails_naming_it_without_retrying(tmp_path):
    """botocore already retried anything transient before raising ClientError."""
    store = _store_for([L30], [RED])

    with pytest.raises(RuntimeError, match=re.escape(asset_url(L30, FMASK))):
        download_granules(store, [L30], BANDS, tmp_path)

    fmask_key = _split(asset_url(L30, FMASK))
    assert sum((r["Bucket"], r["Key"]) == fmask_key for r in store.requests) == 1


def test_no_granules_downloads_nothing(tmp_path):
    store = _store_for([], BANDS)

    assert download_granules(store, [], BANDS, tmp_path) == []
    assert store.requests == []
