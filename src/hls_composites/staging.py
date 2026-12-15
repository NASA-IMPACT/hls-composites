"""Copy the input band assets to local disk before compositing.

LP DAAC's buckets bill every request to the requester. Each asset is fetched
whole, in one GetObject, so a composite costs one request per band file. The
dask block size then sets memory use only, not the request count.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from botocore.exceptions import ClientError, HTTPClientError

from hls_composites.bands import BandSpec
from hls_composites.composite import asset_url
from hls_composites.discovery import REQUEST_PAYER
from hls_composites.models import Granule

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client

DEFAULT_MAX_WORKERS = 8
"""Concurrent downloads. Kept under botocore's default pool of 10 connections."""

DEFAULT_MAX_ATTEMPTS = 3
"""Attempts per asset when its body stream drops partway through."""

COPY_BUFFER_BYTES = 1024 * 1024


def _download(s3_client: S3Client, url: str, path: Path, max_attempts: int) -> None:
    bucket, key = url.removeprefix("s3://").split("/", 1)
    last_error: Exception | None = None
    for _ in range(max_attempts):
        try:
            response = s3_client.get_object(
                Bucket=bucket, Key=key, RequestPayer=REQUEST_PAYER
            )
            with path.open("wb") as file:
                shutil.copyfileobj(response["Body"], file, COPY_BUFFER_BYTES)
            return
        except ClientError as error:
            # botocore has already retried throttling and server errors.
            raise RuntimeError(f"could not download {url}: {error}") from error
        except HTTPClientError as error:
            last_error = error
    raise RuntimeError(
        f"could not download {url} in {max_attempts} attempts: {last_error}"
    ) from last_error


def download_granules(
    s3_client: S3Client,
    granules: Sequence[Granule],
    bands: Sequence[BandSpec],
    dest: Path,
    max_workers: int = DEFAULT_MAX_WORKERS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> list[Granule]:
    """Download each band asset of each granule into `dest`.

    Parameters
    ----------
    s3_client : mypy_boto3_s3.client.S3Client
        An S3 client carrying credentials that can read the granules.
    granules : sequence of Granule
        The granules to download.
    bands : sequence of BandSpec
        The bands to download for every granule.
    dest : pathlib.Path
        An existing directory the assets are written to.
    max_workers : int, optional
        Concurrent downloads, by default `DEFAULT_MAX_WORKERS`.
    max_attempts : int, optional
        Attempts per asset when its body stream drops, by default
        `DEFAULT_MAX_ATTEMPTS`.

    Returns
    -------
    list of Granule
        The granules in the same order, each with a `path` under `dest`, so
        `asset_url` names the local copies.

    Raises
    ------
    RuntimeError
        If an asset could not be downloaded. The message names its URL.
    """
    local = [replace(g, path=str(dest / g.path.rsplit("/", 1)[-1])) for g in granules]
    jobs = [
        (asset_url(remote, band), Path(asset_url(copy, band)))
        for remote, copy in zip(granules, local, strict=True)
        for band in bands
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_download, s3_client, url, path, max_attempts)
            for url, path in jobs
        ]
        for future in futures:
            future.result()
    return local
