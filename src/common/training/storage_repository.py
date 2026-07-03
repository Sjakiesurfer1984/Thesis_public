"""Object storage abstraction: saves and loads training results.

Every training job produces two outputs: a metrics JSON and a model checkpoint.
Both are written to object storage via this interface. The training code calls
storage.save(key, bytes) and never knows whether the bytes go to MinIO on a
laptop, AWS S3, or Azure Blob Storage.

THE STRATEGY PATTERN IN ACTION
-------------------------------
StorageRepository is an abstract base class with three methods: save, load, exists.
Two concrete implementations exist:
  - S3CompatibleStorageRepository: works with MinIO (local) and AWS S3 (production)
  - AzureBlobStorageRepository: works with Azure Blob Storage

build_storage_repository(config) inspects the endpoint URL and picks the right one:
  - URL contains "blob.core.windows.net" -> Azure
  - anything else (including MinIO) -> S3-compatible

If a third backend is ever needed, add a third implementation of the same
interface and add one more condition to build_storage_repository(). Nothing
else in the codebase changes. This is the Repository pattern combined with
the Strategy pattern.

HOW THE SWITCH BETWEEN LOCAL AND CLOUD WORKS
---------------------------------------------
One config field: storage_endpoint_url.
  - Local: "http://minio:9000" (Docker service name)
  - AWS: null (boto3 defaults to the real S3 endpoint)
  - Azure: "https://<account>.blob.core.windows.net"

The training code, the metrics saving, and the checkpoint saving are
identical regardless of which backend is behind the endpoint. The
StorageRepository hides the difference completely.

KEY PATH CONVENTION
--------------------
All objects follow the same hierarchy:
  metrics/tier{N}/seed{S}/checkpoint{C}.json
  checkpoints/tier{N}/seed{S}/checkpoint{C}.pt
  attention_graphs/tier3/seed{S}/checkpoint{C}/dense.npz

This makes results predictable and queryable: the analysis pipeline knows
exactly where to find any job's metrics without scanning the bucket.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import boto3
from botocore.exceptions import ClientError


class StorageRepository(ABC):
    """Abstract interface for object storage. Three methods, nothing else.

    save(): write bytes to a key (metrics JSON, model checkpoint)
    load(): read bytes from a key (used by the analysis pipeline)
    exists(): check if a key exists (used for idempotency checks)
    """

    @abstractmethod
    def save(self, key: str, data: bytes) -> None:
        """Write raw bytes to the given key. Overwrites if the key already exists."""
        ...

    @abstractmethod
    def load(self, key: str) -> bytes:
        """Read raw bytes from the given key. Raises if the key does not exist."""
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if a key exists without downloading the data."""
        ...


class S3CompatibleStorageRepository(StorageRepository):
    """Works with MinIO (local testing) and AWS S3 (production).

    Uses the boto3 S3 client, which speaks the S3 API protocol. MinIO
    implements the same protocol, so the same client works for both.
    The endpoint_url parameter is what switches between them:
      - None or omitted: real S3 (s3.amazonaws.com)
      - "http://minio:9000": local MinIO

    Creates the bucket automatically if it doesn't exist (convenience for
    local testing where MinIO starts empty). In production S3, buckets are
    usually pre-created by the deployment script.
    """

    def __init__(
        self,
        bucket: str,
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        region: str = "us-east-1",
    ) -> None:
        self._bucket = bucket
        # Create the boto3 S3 client. If endpoint_url is set, all API calls
        # go to that URL instead of the real S3 endpoint.
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )
        # Auto-create the bucket if it doesn't exist. Idempotent: if the
        # bucket already exists, this is a no-op (list_buckets + check).
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self) -> None:
        """Create the bucket if it doesn't exist yet."""
        existing = {b["Name"] for b in self._client.list_buckets().get("Buckets", [])}
        if self._bucket not in existing:
            self._client.create_bucket(Bucket=self._bucket)

    def save(self, key: str, data: bytes) -> None:
        """Write bytes to S3/MinIO. Overwrites if the key already exists."""
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data)

    def load(self, key: str) -> bytes:
        """Read bytes from S3/MinIO. Raises ClientError if the key does not exist."""
        return self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read()

    def exists(self, key: str) -> bool:
        """Check if a key exists without downloading the data."""
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except ClientError:
            return False


class AzureBlobStorageRepository(StorageRepository):
    """Azure Blob Storage backend.

    Used when the endpoint URL contains "blob.core.windows.net".
    In this case the config fields map differently:
      storage_access_key  = Azure storage account name
      storage_secret_key  = Azure storage account key
      storage_endpoint_url = https://<account>.blob.core.windows.net
      storage_bucket = Azure container name (not an S3 bucket)

    The azure-storage-blob package is imported inside this class only,
    so it is not a hard dependency for AWS or local runs.
    """

    def __init__(
        self,
        container: str,
        account_name: str,
        account_key: str,
        endpoint_url: str,
    ) -> None:
        # Lazy import: azure-storage-blob is only needed for Azure runs.
        # AWS and local runs never import this package.
        from azure.storage.blob import BlobServiceClient  # type: ignore

        self._container = container
        self._client = BlobServiceClient(
            account_url=endpoint_url,
            credential=account_key,
        )
        # Auto-create the container if it doesn't exist
        cc = self._client.get_container_client(container)
        if not cc.exists():
            cc.create_container()

    def save(self, key: str, data: bytes) -> None:
        self._client.get_blob_client(self._container, key).upload_blob(
            data, overwrite=True
        )

    def load(self, key: str) -> bytes:
        return (
            self._client.get_blob_client(self._container, key).download_blob().readall()
        )

    def exists(self, key: str) -> bool:
        return self._client.get_blob_client(self._container, key).exists()


def build_storage_repository(config) -> StorageRepository:
    """Factory: picks the right storage backend from config.

    Inspects storage_endpoint_url:
      - Contains "blob.core.windows.net" -> AzureBlobStorageRepository
      - Anything else (MinIO, AWS S3, null) -> S3CompatibleStorageRepository

    Called once per tier at startup in run_experiment.py. The returned
    StorageRepository is stored in the TierHandler and passed to every
    training function call for that tier.
    """
    endpoint = config.storage_endpoint_url or ""

    if "blob.core.windows.net" in endpoint:
        return AzureBlobStorageRepository(
            container=config.storage_bucket,
            account_name=config.storage_access_key,
            account_key=config.storage_secret_key,
            endpoint_url=endpoint,
        )

    return S3CompatibleStorageRepository(
        bucket=config.storage_bucket,
        endpoint_url=endpoint or None,
        access_key=config.storage_access_key,
        secret_key=config.storage_secret_key,
    )


def build_storage_repository_from_infra(infra, tier: int) -> StorageRepository:
    """Factory using the new InfrastructureConfig (post-refactor path)."""
    from src.common.config.infrastructure import InfrastructureConfig

    bucket = infra.storage.buckets.get(tier, f"tier{tier}")
    endpoint = infra.storage.endpoint_url or ""

    if "blob.core.windows.net" in endpoint:
        return AzureBlobStorageRepository(
            container=bucket,
            account_name=infra.storage.access_key,
            account_key=infra.storage.secret_key,
            endpoint_url=endpoint,
        )
    return S3CompatibleStorageRepository(
        bucket=bucket,
        endpoint_url=endpoint or None,
        access_key=infra.storage.access_key,
        secret_key=infra.storage.secret_key,
    )










