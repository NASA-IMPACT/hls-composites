import os
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path

import boto3
import dask
import numpy as np
import pytest
import xarray as xr

from hls_composites import pipeline
from hls_composites.bands import DEFAULT_BANDS
from hls_composites.models import DateRange, Granule
from hls_composites.pipeline import (
    LocalDestination,
    S3Destination,
    create_composite,
    object_prefix,
)

JULY = DateRange(date(2015, 7, 1), date(2015, 7, 31))
GRANULES = [Granule("s3://b/g", "L30", date(2015, 7, 10))]
PLATFORMS = [("LANDSAT-8", "OLI")]


@pytest.fixture
def stages(monkeypatch, tmp_path):
    """Stub out discovery, compositing, and writing; record what they saw."""
    captured: dict = {}

    def fake_scan(s3, bucket, tile, date_range, **kwargs):
        captured["scan"] = {"bucket": bucket, "tile": tile, "date_range": date_range}
        return captured.get("granules", GRANULES)

    class FakeDataset:
        """Stands in for a lazy composite; compute() returns itself."""

        def compute(self):
            captured["num_workers"] = dask.config.get("num_workers", None)
            return self

        def __getitem__(self, name):
            # Only ValidCount is read, to tag the rasters with the coverage.
            assert name == "ValidCount"
            return xr.DataArray(np.ones((2, 2), dtype=np.uint8))

    def fake_build(granules, **kwargs):
        captured["build"] = {
            "n": len(granules),
            "granules": list(granules),
            "kwargs": kwargs,
        }
        return FakeDataset()

    def fake_write(computed, dest, tile, date_range, **kwargs):
        dest.mkdir(parents=True, exist_ok=True)
        rasters = {"NDVI": dest / "a.NDVI.tif"}
        rasters["NDVI"].write_bytes(b"x")
        captured["write"] = {"dest": dest, "rasters": rasters}
        return rasters

    def fake_download(s3, granules, bands, dest, **kwargs):
        captured["download"] = {
            "client": s3,
            "granules": list(granules),
            "bands": list(bands),
            "dest": dest,
            "dest_existed": dest.is_dir(),
        }
        return [replace(g, path=str(dest / "local")) for g in granules]

    monkeypatch.setattr(pipeline, "scan_bucket_for_granules", fake_scan)
    monkeypatch.setattr(pipeline, "download_granules", fake_download)
    monkeypatch.setattr(pipeline, "build_composite", fake_build)
    monkeypatch.setattr(pipeline, "write_rasters", fake_write)
    # Reads the inputs' own metadata, which these stubs do not produce.
    monkeypatch.setattr(pipeline, "read_platforms", lambda s3, granules: PLATFORMS)
    # Metadata reads the written rasters, which these stubs do not produce.
    # Tests that care about it override this.
    monkeypatch.setattr(pipeline, "write_metadata", lambda *a, **k: [])
    monkeypatch.setattr(
        pipeline, "write_browse_images", lambda computed, granule_dir: []
    )
    monkeypatch.setattr(pipeline, "write_manifest", lambda *a, **k: None)
    # The host running the tests may itself sit in a memory-limited cgroup.
    monkeypatch.setattr(pipeline, "container_memory_limit", lambda: None)
    # No boto3 stub: discovery and upload are faked, so the clients the
    # pipeline builds are never used to make a request.
    return captured


def run(destination, **overrides):
    kwargs = {
        "tile_id": "14TPN",
        "date_range": JULY,
        "input_bucket": "in-bucket",
        "destination": destination,
    }
    kwargs.update(overrides)
    return create_composite(**kwargs)


class TestObjectPrefix:
    def test_prefix_precedes_the_granule_id(self):
        assert object_prefix("M30/data", "GRAN") == "M30/data/GRAN"

    @pytest.mark.parametrize("prefix", ["", "/", "  "])
    def test_blank_prefix_leaves_the_granule_at_the_root(self, prefix):
        assert object_prefix(prefix, "GRAN") == "GRAN"

    def test_surrounding_slashes_do_not_double_up(self):
        assert object_prefix("/M30/data/", "GRAN") == "M30/data/GRAN"


class TestLocalDestination:
    def test_writes_into_the_given_directory(self, stages, tmp_path):
        result = create_composite(
            tile_id="14TPN",
            date_range=JULY,
            input_bucket="in-bucket",
            destination=LocalDestination(tmp_path),
        )

        assert (
            stages["write"]["dest"] == tmp_path / "HLS.M30.T14TPN.2015182.2015212.v2.0"
        )
        assert result.granule_count == 1
        assert result.uploaded_keys == []
        assert result.found_granules

    def test_does_not_upload(self, stages, monkeypatch, tmp_path):
        def fail(*a, **k):
            raise AssertionError("must not upload for a local destination")

        monkeypatch.setattr(pipeline, "upload_directory", fail)

        run(LocalDestination(tmp_path))


class TestS3Destination:
    def test_uploads_under_prefix_and_granule_id(self, stages, monkeypatch):
        seen: dict = {}

        def fake_upload(client, local_dir, bucket, prefix):
            seen.update(dir=Path(local_dir), bucket=bucket, prefix=prefix)
            return ["key-a", "key-b"]

        monkeypatch.setattr(pipeline, "upload_directory", fake_upload)

        result = run(S3Destination("out-bucket", "M30/data"))

        assert seen["bucket"] == "out-bucket"
        assert seen["prefix"] == "M30/data/HLS.M30.T14TPN.2015182.2015212.v2.0"
        assert result.uploaded_keys == ["key-a", "key-b"]

    def test_reports_the_count_and_full_destination(self, stages, monkeypatch):
        monkeypatch.setattr(pipeline, "upload_directory", lambda *a, **k: ["a", "b"])
        messages: list[str] = []

        run(S3Destination("out-bucket", "M30/data"), on_progress=messages.append)

        assert messages[-1] == (
            "Uploaded 2 files to "
            "s3://out-bucket/M30/data/HLS.M30.T14TPN.2015182.2015212.v2.0"
        )

    def test_builds_in_a_temporary_directory_that_is_cleaned_up(
        self, stages, monkeypatch
    ):
        """A failed run must not leave the product behind on the instance."""
        monkeypatch.setattr(pipeline, "upload_directory", lambda *a, **k: [])

        run(S3Destination("out-bucket"))

        work_dir = stages["write"]["dest"].parent
        assert not work_dir.exists()


class TestDaskThreads:
    def granules(self, n):
        return [Granule(f"s3://b/g{i}", "L30", date(2015, 7, 10)) for i in range(n)]

    def test_no_memory_limit_keeps_the_configured_threads(self, stages, tmp_path):
        with dask.config.set(num_workers=4):
            run(LocalDestination(tmp_path))

        assert stages["num_workers"] == 4

    def test_small_stack_keeps_the_configured_threads(
        self, stages, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(pipeline, "container_memory_limit", lambda: 3600 * 2**20)
        stages["granules"] = self.granules(30)

        with dask.config.set(num_workers=4):
            run(LocalDestination(tmp_path))

        assert stages["num_workers"] == 4
        assert stages["build"]["kwargs"]["block_size"] == 512

    def test_deep_stack_shrinks_blocks(self, stages, monkeypatch, tmp_path):
        monkeypatch.setattr(pipeline, "container_memory_limit", lambda: 3600 * 2**20)
        stages["granules"] = self.granules(231)
        messages: list[str] = []

        with dask.config.set(num_workers=4):
            run(LocalDestination(tmp_path), on_progress=messages.append)

        assert stages["num_workers"] == 3
        assert stages["build"]["kwargs"]["block_size"] == 256
        assert any("with 3 dask threads on 256 px blocks" in m for m in messages)
        assert not any("exceeds" in m for m in messages)

    def test_warns_when_one_thread_is_estimated_not_to_fit(
        self, stages, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(pipeline, "container_memory_limit", lambda: 3600 * 2**20)
        stages["granules"] = self.granules(1000)
        messages: list[str] = []

        run(LocalDestination(tmp_path), on_progress=messages.append)

        assert stages["num_workers"] == 1
        assert any("exceeds the 3600 MiB limit" in m for m in messages)


class TestNoGranules:
    def test_reports_zero_and_writes_nothing(self, stages, tmp_path):
        """No inputs means no product; the CLI turns this into exit_codes.NO_INPUTS."""
        stages["granules"] = []

        result = create_composite(
            tile_id="14TPN",
            date_range=JULY,
            input_bucket="in-bucket",
            destination=LocalDestination(tmp_path),
        )

        assert result.granule_count == 0
        assert not result.found_granules
        assert list(tmp_path.iterdir()) == []

    def test_nothing_is_uploaded(self, stages, monkeypatch):
        stages["granules"] = []

        def fail(*args, **kwargs):
            raise AssertionError("must not upload without a composite")

        monkeypatch.setattr(pipeline, "upload_directory", fail)

        result = create_composite(
            tile_id="14TPN",
            date_range=JULY,
            input_bucket="in-bucket",
            destination=S3Destination("out-bucket"),
        )

        assert result.uploaded_keys == []

    def test_does_not_composite(self, stages, tmp_path):
        stages["granules"] = []

        run(LocalDestination(tmp_path))

        assert "build" not in stages


class TestReaderRole:
    def test_role_is_passed_to_the_credential_scope(
        self, stages, monkeypatch, tmp_path
    ):
        seen: dict = {}

        from contextlib import contextmanager

        @contextmanager
        def fake_env(role_arn, **kwargs):
            seen["role_arn"] = role_arn
            yield boto3.Session()

        monkeypatch.setattr(pipeline, "assumed_role_env", fake_env)

        run(LocalDestination(tmp_path), role_arn="arn:aws:iam::1:role/r")

        assert seen["role_arn"] == "arn:aws:iam::1:role/r"

    def test_progress_names_the_identity_used(self, stages, tmp_path):
        messages: list[str] = []

        run(LocalDestination(tmp_path), on_progress=messages.append)

        assert any("ambient credentials" in m for m in messages)


class TestMetadata:
    def test_metadata_is_written_for_the_granule_directory(
        self, stages, monkeypatch, tmp_path
    ):
        written: dict = {}

        def fake_write_metadata(
            tile_id,
            date_range,
            granule_dir,
            rasters,
            browse_images,
            inputs=None,
            platforms=None,
        ):
            written.update(
                tile_id=tile_id,
                granule_dir=Path(granule_dir),
                rasters=rasters,
                platforms=platforms,
                inputs=list(inputs or []),
                browse_images=browse_images,
            )
            return []

        monkeypatch.setattr(pipeline, "write_metadata", fake_write_metadata)
        monkeypatch.setattr(
            pipeline,
            "write_browse_images",
            lambda computed, granule_dir: [granule_dir / "a.NDVI.png"],
        )

        run(LocalDestination(tmp_path))

        assert written["tile_id"] == "14TPN"
        assert written["granule_dir"] == stages["write"]["dest"]
        assert written["rasters"] == stages["write"]["rasters"]
        # Provenance: the discovered granules reach the metadata.
        assert written["inputs"] == GRANULES
        # The rendered previews are referenced from the metadata.
        assert written["browse_images"] == [stages["write"]["dest"] / "a.NDVI.png"]

    def test_no_metadata_when_no_granules_were_found(
        self, stages, monkeypatch, tmp_path
    ):
        """There is no product to describe."""
        stages["granules"] = []

        def fail(*args, **kwargs):
            raise AssertionError("must not write metadata without a composite")

        monkeypatch.setattr(pipeline, "write_metadata", fail)

        run(LocalDestination(tmp_path))

    def test_a_metadata_failure_fails_the_run(self, stages, monkeypatch, tmp_path):
        """Better a retryable failure than a granule the DAAC cannot ingest."""

        def boom(*args, **kwargs):
            raise RuntimeError("no CRS")

        monkeypatch.setattr(pipeline, "write_metadata", boom)

        with pytest.raises(RuntimeError, match="no CRS"):
            run(LocalDestination(tmp_path))

    def test_metadata_is_written_before_upload(self, stages, monkeypatch, tmp_path):
        """Order matters: the documents must be in the directory to be uploaded."""
        order: list[str] = []

        monkeypatch.setattr(
            pipeline,
            "write_metadata",
            lambda *a, **k: order.append("metadata") or [],
        )
        monkeypatch.setattr(
            pipeline,
            "upload_directory",
            lambda *a, **k: order.append("upload") or [],
        )

        run(S3Destination("out-bucket"))

        assert order == ["metadata", "upload"]


class TestPlatforms:
    def test_read_with_the_discovery_client_for_the_discovered_granules(
        self, stages, monkeypatch, tmp_path
    ):
        """The discovery client carries the credentials that can read the inputs."""
        seen: dict = {}
        original_scan = pipeline.scan_bucket_for_granules

        def recording_scan(client, *args, **kwargs):
            seen["scan_client"] = client
            return original_scan(client, *args, **kwargs)

        def recording_read(client, granules):
            seen.update(read_client=client, granules=granules)
            return PLATFORMS

        monkeypatch.setattr(pipeline, "scan_bucket_for_granules", recording_scan)
        monkeypatch.setattr(pipeline, "read_platforms", recording_read)

        run(LocalDestination(tmp_path))

        assert seen["read_client"] is seen["scan_client"]
        assert seen["granules"] == GRANULES

    def test_a_read_failure_stops_the_run_before_compositing(
        self, stages, monkeypatch, tmp_path
    ):
        """An input with no metadata is found out before the expensive part."""

        def boom(client, granules):
            raise RuntimeError("could not read s3://b/g.cmr.xml")

        monkeypatch.setattr(pipeline, "read_platforms", boom)

        with pytest.raises(RuntimeError, match="g.cmr.xml"):
            run(LocalDestination(tmp_path))

        assert "build" not in stages

    def test_reach_the_metadata(self, stages, monkeypatch, tmp_path):
        written: dict = {}
        monkeypatch.setattr(
            pipeline,
            "write_metadata",
            lambda *a, platforms, **k: written.update(platforms=platforms) or [],
        )

        run(LocalDestination(tmp_path))

        assert written["platforms"] == PLATFORMS


class TestStaging:
    def test_inputs_are_downloaded_with_the_discovery_client(
        self, stages, monkeypatch, tmp_path
    ):
        seen: dict = {}
        original_scan = pipeline.scan_bucket_for_granules

        def recording_scan(client, *args, **kwargs):
            seen["scan_client"] = client
            return original_scan(client, *args, **kwargs)

        monkeypatch.setattr(pipeline, "scan_bucket_for_granules", recording_scan)

        run(LocalDestination(tmp_path))

        assert stages["download"]["client"] is seen["scan_client"]
        assert stages["download"]["granules"] == GRANULES
        assert stages["download"]["bands"] == DEFAULT_BANDS
        assert stages["download"]["dest_existed"]

    def test_the_composite_reads_the_local_copies(self, stages, tmp_path):
        run(LocalDestination(tmp_path))

        dest = stages["download"]["dest"]
        assert stages["build"]["granules"] == [
            replace(g, path=str(dest / "local")) for g in GRANULES
        ]
        assert stages["build"]["kwargs"]["bands"] == DEFAULT_BANDS

    def test_downloads_stay_out_of_the_output(self, stages, tmp_path):
        run(LocalDestination(tmp_path))

        assert not stages["download"]["dest"].is_relative_to(tmp_path)

    def test_downloads_are_removed_after_the_run(self, stages, tmp_path):
        run(LocalDestination(tmp_path))

        assert not stages["download"]["dest"].exists()

    def test_downloads_are_removed_when_the_run_fails(
        self, stages, monkeypatch, tmp_path
    ):
        def boom(*args, **kwargs):
            raise RuntimeError("composite failed")

        monkeypatch.setattr(pipeline, "build_composite", boom)

        with pytest.raises(RuntimeError, match="composite failed"):
            run(LocalDestination(tmp_path))

        assert not stages["download"]["dest"].exists()

    def test_nothing_is_downloaded_without_granules(self, stages, tmp_path):
        stages["granules"] = []

        run(LocalDestination(tmp_path))

        assert "download" not in stages

    def test_metadata_names_the_remote_inputs(self, stages, monkeypatch, tmp_path):
        written: dict = {}
        monkeypatch.setattr(
            pipeline,
            "write_metadata",
            lambda *a, inputs, **k: written.update(inputs=list(inputs)) or [],
        )

        run(LocalDestination(tmp_path))

        assert written["inputs"] == GRANULES


class TestRequesterPays:
    def test_reads_are_billed_to_the_requester(self, stages, monkeypatch, tmp_path):
        """Set during discovery, which is when GDAL and boto3 need it."""
        monkeypatch.delenv("AWS_REQUEST_PAYER", raising=False)
        seen: list[str | None] = []

        original = pipeline.scan_bucket_for_granules

        def recording_scan(*args, **kwargs):
            seen.append(os.environ.get("AWS_REQUEST_PAYER"))
            return original(*args, **kwargs)

        monkeypatch.setattr(pipeline, "scan_bucket_for_granules", recording_scan)

        run(LocalDestination(tmp_path))

        assert seen == ["requester"]

    def test_the_variable_does_not_leak_past_the_reads(
        self, stages, monkeypatch, tmp_path
    ):
        """The upload runs unbilled, as its own identity."""
        monkeypatch.delenv("AWS_REQUEST_PAYER", raising=False)

        run(LocalDestination(tmp_path))

        assert "AWS_REQUEST_PAYER" not in os.environ


class TestCredentialFreshness:
    """boto3's default session caches the first credentials it resolves."""

    def test_discovery_client_carries_the_assumed_credentials(
        self, stages, monkeypatch, tmp_path
    ):
        import boto3

        for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AMBIENT")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ambient-secret")
        boto3.client("sts")  # populate the default session, as assume_role does

        @contextmanager
        def fake_env(role_arn, **kwargs):
            monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASSUMED")
            monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "assumed-secret")
            monkeypatch.setenv("AWS_SESSION_TOKEN", "token")
            yield boto3.Session(
                aws_access_key_id="ASSUMED",
                aws_secret_access_key="assumed-secret",
                aws_session_token="token",
            )

        monkeypatch.setattr(pipeline, "assumed_role_env", fake_env)

        seen: dict = {}
        original = pipeline.scan_bucket_for_granules

        def recording(client, *args, **kwargs):
            seen["key"] = client._request_signer._credentials.access_key
            return original(client, *args, **kwargs)

        monkeypatch.setattr(pipeline, "scan_bucket_for_granules", recording)

        run(LocalDestination(tmp_path), role_arn="arn:aws:iam::1:role/reader")

        assert seen["key"] == "ASSUMED"


class TestManifest:
    def test_written_for_s3_with_the_destination_uri(self, stages, monkeypatch):
        seen: dict = {}

        def fake_manifest(granule_dir, bucket_uri, granule_id):
            seen.update(bucket_uri=bucket_uri, granule_id=granule_id)

        monkeypatch.setattr(pipeline, "write_manifest", fake_manifest)
        monkeypatch.setattr(pipeline, "upload_directory", lambda *a, **k: [])

        run(S3Destination("out-bucket", "M30/data"))

        assert seen["bucket_uri"] == f"s3://out-bucket/M30/data/{seen['granule_id']}"

    def test_not_written_for_a_local_destination(self, stages, monkeypatch, tmp_path):
        """Its URIs name a bucket a local run never uploads to."""

        def fail(*args, **kwargs):
            raise AssertionError("no manifest without a destination bucket")

        monkeypatch.setattr(pipeline, "write_manifest", fail)

        run(LocalDestination(tmp_path))

    def test_written_before_upload(self, stages, monkeypatch):
        """It checksums the other files, so they must all already exist."""
        order: list[str] = []

        monkeypatch.setattr(
            pipeline, "write_manifest", lambda *a, **k: order.append("manifest")
        )
        monkeypatch.setattr(
            pipeline,
            "upload_directory",
            lambda *a, **k: order.append("upload") or [],
        )

        run(S3Destination("out-bucket"))

        assert order == ["manifest", "upload"]
