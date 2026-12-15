"""Credential scoping and S3 upload for running against LP DAAC and the output bucket.

Reading LP DAAC data needs an IAM role this account can assume; writing composites
needs the job's own role. Both identities live in one process, so the assumed
credentials are held on a dedicated session that only the read side uses.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import boto3

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client

DEFAULT_SESSION_NAME = "hls-composites"


@contextmanager
def assumed_role_session(
    role_arn: str | None, session_name: str = DEFAULT_SESSION_NAME
) -> Iterator[boto3.Session]:
    """Yield a session holding `role_arn`'s credentials.

    A falsy `role_arn` yields an ordinary session on the ambient credential
    chain -- the local path, where the role cannot be assumed. The container
    always sets the variable, so an empty string has to mean "no role" too.

    Parameters
    ----------
    role_arn : str or None
        Role to assume, or None/empty to use ambient credentials.
    session_name : str, optional
        STS session name, by default `DEFAULT_SESSION_NAME`.

    Yields
    ------
    boto3.Session
        A session carrying the assumed credentials, or an ambient one when no
        role was given.

    Raises
    ------
    RuntimeError
        If the role could not be assumed.
    """
    if not role_arn:
        yield boto3.Session()
        return

    try:
        # A dedicated session, so this call does not populate the module
        # default with ambient credentials for everything that follows.
        response = (
            boto3.Session()
            .client("sts")
            .assume_role(RoleArn=role_arn, RoleSessionName=session_name)
        )
    except Exception as error:
        raise RuntimeError(f"could not assume {role_arn}: {error}") from error

    credentials = response["Credentials"]
    yield boto3.Session(
        aws_access_key_id=credentials["AccessKeyId"],
        aws_secret_access_key=credentials["SecretAccessKey"],
        aws_session_token=credentials["SessionToken"],
    )


def upload_directory(
    s3_client: S3Client, local_dir: Path, bucket: str, prefix: str
) -> list[str]:
    """Upload every file under `local_dir` to `bucket` beneath `prefix`.

    Parameters
    ----------
    s3_client : mypy_boto3_s3.client.S3Client
        Client to upload with. Built from the caller's own credentials, so
        the upload runs as the job role rather than any assumed role.
    local_dir : pathlib.Path
        Directory whose files are uploaded, recursively.
    bucket : str
        Destination bucket.
    prefix : str
        Key prefix the directory's contents are placed under.

    Returns
    -------
    list of str
        The keys written, in upload order.
    """
    local_dir = Path(local_dir)
    root = prefix.rstrip("/")
    keys = []
    for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
        key = f"{root}/{path.relative_to(local_dir).as_posix()}"
        s3_client.upload_file(str(path), bucket, key)
        keys.append(key)
    return keys
