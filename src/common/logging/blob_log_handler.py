"""BlobStorageLogHandler: uploads accumulated log records to Blob Storage.

Single responsibility: mirror Python log records to a blob so the
experiment is observable from outside the VM without SSH. Works by
buffering records in memory and overwriting the blob every flush_interval
seconds on a background thread. The blob grows monotonically throughout
the run and contains the complete log when the run finishes.

Why overwrite rather than append: the StorageRepository interface exposes
save(key, bytes) which maps to a PUT on Azure Blob and a PUT on S3/MinIO.
Both overwrite the object. Append blob is an Azure-only concept with a
different API, and S3 has no native append at all. Overwriting the whole
buffer keeps the interface uniform and still gives you a growing log -
the blob is just re-uploaded in full each flush, which is fine for a
buffer that is at most a few MB.

Usage in run_experiment.py:
    from src.common.logging.blob_log_handler import BlobStorageLogHandler
    handler = BlobStorageLogHandler(storage, key="logs/run_20260702_134500.log")
    logging.getLogger().addHandler(handler)
    ... run experiment ...
    handler.close()   # final flush before exit
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.common.training.storage_repository import StorageRepository


class BlobStorageLogHandler(logging.Handler):
    """Logging handler that periodically writes accumulated records to a blob.

    Parameters
    ----------
    storage
        Storage backend (MinIO or Azure Blob). Must implement save(key, data).
    key
        Blob key where the log file is stored, e.g. "logs/run_20260702.log".
    flush_interval
        Seconds between uploads. Default 30. Lower values give more
        real-time visibility at the cost of more PUT requests.
    """

    def __init__(
        self,
        storage: StorageRepository,
        key: str,
        flush_interval: int = 30,
    ) -> None:
        super().__init__()
        self._storage = storage
        self._key = key
        self._flush_interval = flush_interval
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._thread = threading.Thread(
            target=self._flush_loop,
            daemon=True,
            name="blob-log-flusher",
        )
        self._thread.start()

    # ------------------------------------------------------------------
    # logging.Handler contract
    # ------------------------------------------------------------------

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record) + "\n"
            with self._lock:
                self._lines.append(line)
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        self._upload()
        super().flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=15)
        self._upload()
        super().close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _flush_loop(self) -> None:
        while not self._stop.wait(timeout=self._flush_interval):
            self._upload()

    def _upload(self) -> None:
        with self._lock:
            content = "".join(self._lines)
        if not content:
            return
        try:
            self._storage.save(self._key, content.encode("utf-8"))
        except Exception:
            # Logging must never raise. If the upload fails, the in-memory
            # buffer is still intact and will be retried on the next flush.
            pass




