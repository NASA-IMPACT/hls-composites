import os
from typing import ClassVar

import boto3
import pytest
from moto import mock_aws
from moto.core import DEFAULT_ACCOUNT_ID

from hls_composites.aws import assumed_role_session, upload_directory

ROLE_ARN = f"arn:aws:iam::{DEFAULT_ACCOUNT_ID}:role/reader"


@pytest.fixture(autouse=True)
def clean_credentials(monkeypatch):
    """No ambient credentials, so every credential a test sees is its own."""
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)


class FakeSts:
    """A minimal STS stub."""

    CREDENTIALS: ClassVar[dict[str, str]] = {
        "AccessKeyId": "ASIAFAKE",
        "SecretAccessKey": "secret",
        "SessionToken": "token",
    }

    def __init__(self):
        self.calls: list[dict] = []

    def assume_role(self, **kwargs):
        self.calls.append(kwargs)
        return {"Credentials": self.CREDENTIALS}


class FakeSession:
    """A session that hands back the stubbed STS client and records its keys."""

    def __init__(self, sts: "FakeSts", **kwargs):
        self._sts = sts
        self.kwargs = kwargs

    def client(self, service: str, *args, **kwargs):
        return self._sts


@pytest.fixture
def fake_sts(monkeypatch):
    sts = FakeSts()
    monkeypatch.setattr(boto3, "Session", lambda **kwargs: FakeSession(sts, **kwargs))
    return sts


class TestCredentialScoping:
    """What the context manager yields. No AWS involved."""

    @pytest.mark.parametrize("role_arn", [None, ""])
    def test_absent_role_yields_an_ambient_session(self, fake_sts, role_arn):
        """An empty string counts as absent -- the container always sets the var."""
        with assumed_role_session(role_arn) as session:
            assert session.kwargs == {}

        assert fake_sts.calls == []

    def test_role_yields_a_session_with_its_credentials(self, fake_sts):
        with assumed_role_session("arn:aws:iam::123456789012:role/reader") as session:
            assert session.kwargs == {
                "aws_access_key_id": "ASIAFAKE",
                "aws_secret_access_key": "secret",
                "aws_session_token": "token",
            }

        assert fake_sts.calls[0]["RoleArn"].endswith("role/reader")

    def test_role_leaves_the_environment_untouched(self, fake_sts):
        """The upload that follows runs as the job's own role."""
        before = dict(os.environ)

        with assumed_role_session("arn:aws:iam::123456789012:role/reader"):
            assert dict(os.environ) == before


class TestAssumeRole:
    """Real STS behaviour, via moto."""

    @mock_aws
    def test_session_carries_temporary_credentials(self):
        """Reads the real STS response shape, against real botocore plumbing.

        Temporary keys start with ASIA (long-lived ones with AKIA), so this
        also catches taking the wrong field out of the response.
        """
        ambient = boto3.Session().get_credentials().access_key

        with assumed_role_session(ROLE_ARN) as session:
            credentials = session.get_credentials()
            assert credentials.access_key.startswith("ASIA")
            assert credentials.access_key != ambient
            assert credentials.token

    @mock_aws
    def test_failure_to_assume_names_the_role(self):
        """A malformed ARN fails botocore's own validation, not a stub's."""
        with pytest.raises(RuntimeError, match="short"), assumed_role_session("short"):
            pass


def make_bucket(name: str = "out-bucket"):
    """A real (moto) S3 client with `name` created."""
    s3 = boto3.client("s3")
    s3.create_bucket(
        Bucket=name,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    return s3


def keys_in(s3, bucket: str = "out-bucket") -> list[str]:
    listing = s3.list_objects_v2(Bucket=bucket)
    return sorted(item["Key"] for item in listing.get("Contents", []))


@mock_aws
class TestUploadDirectory:
    def test_uploads_every_file_under_the_granule_prefix(self, tmp_path):
        s3 = make_bucket()
        dest = tmp_path / "HLS.M30.T14TPN.2020032.2020060.v2.0"
        dest.mkdir()
        for name in ("a.NDVI.tif", "a.EVI.tif"):
            (dest / name).write_bytes(b"x")

        keys = upload_directory(s3, dest, "out-bucket", dest.name)

        assert keys == [
            "HLS.M30.T14TPN.2020032.2020060.v2.0/a.EVI.tif",
            "HLS.M30.T14TPN.2020032.2020060.v2.0/a.NDVI.tif",
        ]
        assert keys_in(s3) == keys

    def test_nested_files_keep_their_relative_path(self, tmp_path):
        s3 = make_bucket()
        dest = tmp_path / "granule"
        (dest / "sub").mkdir(parents=True)
        (dest / "sub" / "b.tif").write_bytes(b"x")

        assert upload_directory(s3, dest, "out-bucket", "granule") == [
            "granule/sub/b.tif"
        ]
        assert keys_in(s3) == ["granule/sub/b.tif"]

    def test_empty_directory_uploads_nothing(self, tmp_path):
        s3 = make_bucket()
        dest = tmp_path / "granule"
        dest.mkdir()

        assert upload_directory(s3, dest, "out-bucket", "granule") == []
        assert keys_in(s3) == []

    def test_content_survives_the_round_trip(self, tmp_path):
        s3 = make_bucket()
        dest = tmp_path / "granule"
        dest.mkdir()
        (dest / "a.NDVI.tif").write_bytes(b"pixels")

        upload_directory(s3, dest, "out-bucket", "M30/data/granule")

        body = s3.get_object(Bucket="out-bucket", Key="M30/data/granule/a.NDVI.tif")
        assert body["Body"].read() == b"pixels"
