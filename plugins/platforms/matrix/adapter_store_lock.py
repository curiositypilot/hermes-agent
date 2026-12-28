"""Exclusive ownership of the Matrix crypto store and of the account/device it belongs to.

Two clients on one store each keep the Olm sessions in memory; the second one encrypts room keys
from a stale copy and the recipients' devices can no longer decrypt.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from plugins.platforms.matrix.adapter import MatrixAdapter


class MatrixStoreLockMixin:
    """The two lock methods of upstream PR #101220."""

    def _acquire_matrix_store_lock(self: MatrixAdapter) -> bool:
        from gateway.status import _get_scope_lock_path, _try_acquire_file_lock

        client = self._client
        if client is None or not client.mxid or not client.device_id:
            self._set_fatal_error(
                "matrix_device_unknown", "Matrix E2EE requires a resolved account and device", retryable=True)
            return False
        assert self._store_dir is not None, "Matrix store must be resolved before claiming ownership"
        handle = (self._store_dir / "adapter.lock").open("a+")
        if not _try_acquire_file_lock(handle):
            handle.close()
            self._set_fatal_error("matrix_store_busy", "Matrix crypto store is already in use", retryable=True)
            return False
        if not self._acquire_platform_lock(
                "matrix-crypto-store", str(self._crypto_db_path.resolve()), "Matrix crypto store"):
            handle.close()
            return False
        identity = json.dumps([str(client.mxid), str(client.device_id)])
        device_path = _get_scope_lock_path("matrix-device-owner", identity).with_suffix(".lock")
        try:
            device_path.parent.mkdir(parents=True, exist_ok=True)
            device_handle = device_path.open("a+")
            if not _try_acquire_file_lock(device_handle):
                device_handle.close()
                self._set_fatal_error("matrix_device_busy", "Matrix account/device is already in use", retryable=True)
                self._release_platform_lock()
                handle.close()
                return False
        except BaseException:
            self._release_platform_lock()
            handle.close()
            raise
        self._matrix_device_lock_handle = device_handle
        self._matrix_store_lock_handle = handle
        return True

    def _release_matrix_store_lock(self: MatrixAdapter) -> None:
        """Give the store and device back; a no-op for an adapter that holds neither."""
        handle = getattr(self, "_matrix_store_lock_handle", None)
        if handle is None:
            return
        from gateway.status import _release_file_lock

        device_handle = self._matrix_device_lock_handle
        assert device_handle is not None, "Matrix store and device claims must be held together"
        _release_file_lock(device_handle)
        device_handle.close()
        self._matrix_device_lock_handle = None
        self._release_platform_lock()
        _release_file_lock(handle)
        handle.close()
        self._matrix_store_lock_handle = None
