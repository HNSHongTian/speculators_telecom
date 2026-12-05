"""Hidden-state acquisition for training data."""

import asyncio
import logging
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Protocol, cast

import openai
import torch
from torch.utils.data import get_worker_info

from hs_connectors import HiddenStatesTransfer
from speculators.data_generation.offline import check_hidden_states
from speculators.data_generation.vllm_client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    ClientItem,
    generate_hidden_states_async,
    has_multimodal_content,
)
from speculators.train.data_types import DatasetRecord, GenerationReceipt
from speculators.train.recovery import GenerationRecoveryGuard, SampleUnavailable

logger = logging.getLogger("speculators")

HiddenStateSample = dict[str, torch.Tensor]
HiddenStateResult = HiddenStateSample | SampleUnavailable
OfflineMissingPolicy = Literal["skip", "warn", "raise"]


class HiddenStatesSource(Protocol):
    """Source of hidden states for one training record."""

    def get_one(self, record: DatasetRecord) -> HiddenStateResult:
        """Return hidden states or a structured unavailable result."""

    def get_batch(self, records: Sequence[DatasetRecord]) -> list[HiddenStateResult]:
        """Return one ordered result for each input record."""

    def close(self) -> None:
        """Release source resources."""


def build_client_item(record: DatasetRecord) -> ClientItem:
    """Build a vLLM request payload from a dataset record.

    Text-only records use their preprocessed token IDs. Multimodal records
    also forward their messages so vLLM can resolve image, video, or audio
    inputs through the Chat Completions API.
    """
    out_dict: dict[str, Any] = {"input_ids": record.input_ids.tolist()}

    if record.messages is not None and has_multimodal_content(record.messages):
        out_dict["messages"] = record.messages

    return cast("ClientItem", out_dict)


class OfflineHiddenStatesSource:
    """Load hidden states that were already written to the transfer backend."""

    def __init__(
        self,
        *,
        transfer: HiddenStatesTransfer,
        on_missing: OfflineMissingPolicy,
    ):
        self.transfer = transfer
        self.on_missing = on_missing

    def get_one(self, record: DatasetRecord) -> HiddenStateResult:
        """Load one cached sample by its storage index."""
        cached = self.transfer.get_cached(record.storage_index)
        if cached is not None:
            return cached

        if self.on_missing == "skip":
            return SampleUnavailable()
        if self.on_missing == "warn":
            warnings.warn(
                "Failed to load hidden states for sample "
                f"{record.storage_index}. Skipping...",
                stacklevel=1,
            )
            return SampleUnavailable(
                reason=f"Hidden states unavailable for sample {record.storage_index}"
            )
        raise RuntimeError(
            f"Failed to load hidden states for sample {record.storage_index}."
        )

    def get_batch(self, records: Sequence[DatasetRecord]) -> list[HiddenStateResult]:
        """Load cached samples in input order."""
        return [self.get_one(record) for record in records]

    def close(self) -> None:
        """Offline transfers do not currently own closeable resources."""


class VllmHiddenStatesSource:
    """Generate and retrieve hidden states from one or more vLLM endpoints.

    This source always generates a sample. Cache-miss handling belongs to
    :class:`OfflineHiddenStatesSource`; this object owns the vLLM round trip,
    validation, cleanup, and generation recovery.

    Multiple endpoints are load-balanced round-robin. Each DataLoader worker
    starts at a rank/worker-specific offset so the distribution stays even
    without cross-process synchronization.
    """

    def __init__(
        self,
        *,
        transfer: HiddenStatesTransfer,
        model: str,
        vllm_endpoint: str | Sequence[str] = "http://localhost:8000/v1",
        request_timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        generation_validation_retries: int = 2,
        max_consecutive_generation_failures: int = 20,
        max_transfer_workers: int = 4,
    ):
        if max_transfer_workers <= 0:
            raise ValueError("max_transfer_workers must be > 0")

        endpoints = (
            [vllm_endpoint] if isinstance(vllm_endpoint, str) else list(vllm_endpoint)
        )
        endpoints = [endpoint.strip() for endpoint in endpoints]
        if not endpoints or any(not endpoint for endpoint in endpoints):
            raise ValueError("vllm_endpoint must contain at least one non-empty URL")

        self.transfer = transfer
        self.vllm_endpoints = endpoints
        # Backwards-compatible alias for callers that inspect a single endpoint.
        self.vllm_endpoint = endpoints[0]
        self.model = model
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.max_transfer_workers = max_transfer_workers
        self.clients: list[openai.AsyncOpenAI | None] = [None] * len(endpoints)
        self._request_count = 0
        self._runner: asyncio.Runner | None = None
        self._transfer_executor: ThreadPoolExecutor | None = None
        self._is_setup = False
        self.generation_recovery = GenerationRecoveryGuard(
            retries=generation_validation_retries,
            max_consecutive_failures=max_consecutive_generation_failures,
        )

    @property
    def client(self) -> openai.AsyncOpenAI | None:
        """Backwards-compatible alias for the first endpoint's client."""
        return self.clients[0]

    @client.setter
    def client(self, value: openai.AsyncOpenAI | None) -> None:
        self.clients[0] = value

    def _setup(self) -> None:
        if self._is_setup:
            return

        self.transfer.setup()
        for index, endpoint in enumerate(self.vllm_endpoints):
            if self.clients[index] is None:
                self.clients[index] = openai.AsyncOpenAI(
                    base_url=endpoint,
                    api_key="EMPTY",
                    max_retries=0,
                )
        if self._runner is None:
            self._runner = asyncio.Runner()
        if self._transfer_executor is None:
            self._transfer_executor = ThreadPoolExecutor(
                max_workers=self.max_transfer_workers,
                thread_name_prefix="speculators-hidden-state-transfer",
            )
        self._is_setup = True

    def _worker_slot(self) -> int:
        """Stable per-worker index used to stagger the endpoint round-robin."""
        try:
            rank = int(os.environ.get("RANK", "0"))
        except ValueError:
            rank = 0
        worker_info = get_worker_info()
        if worker_info is None:
            return rank
        return rank * worker_info.num_workers + worker_info.id

    def _next_endpoint_index(self) -> int:
        index = (self._worker_slot() + self._request_count) % len(self.vllm_endpoints)
        self._request_count += 1
        return index

    def _load_generated(
        self,
        record: DatasetRecord,
        receipt: GenerationReceipt,
    ) -> dict[str, torch.Tensor]:
        try:
            loaded_hs = self.transfer.get_generated(receipt.transfer_params)
            if loaded_hs is None:
                raise ValueError(
                    f"Failed to load hidden states for handle {receipt.handle}"
                )

            # Covers token/shape mismatches and non-finite values. The Mooncake
            # transfer performs manifest validation first.
            check_hidden_states(loaded_hs, record.input_ids.tolist())

            try:
                self.transfer.delete(receipt.handle)
            except Exception as cleanup_error:  # noqa: BLE001 - cleanup is best effort
                logger.warning(
                    "Loaded a valid hidden-state sample but failed to delete "
                    "handle %s: %s",
                    receipt.handle,
                    cleanup_error,
                )
            return loaded_hs
        except Exception:
            try:
                self.transfer.delete(receipt.handle)
            except Exception as cleanup_error:  # noqa: BLE001 - cleanup is best effort
                logger.warning(
                    "Failed to clean generated hidden-state handle %s: %s",
                    receipt.handle,
                    cleanup_error,
                )
            raise

    def get_one(
        self,
        record: DatasetRecord,
    ) -> HiddenStateResult:
        """Generate one sample through the batch path."""
        return self.get_batch([record])[0]

    def get_batch(self, records: Sequence[DatasetRecord]) -> list[HiddenStateResult]:
        """Generate samples concurrently and return results in input order."""
        if not records:
            return []
        if not self._is_setup:
            self._setup()
        runner = cast("asyncio.Runner", self._runner)
        return runner.run(self._get_batch_async(records))

    async def _get_batch_async(
        self,
        records: Sequence[DatasetRecord],
    ) -> list[HiddenStateResult]:
        """Run one independent worker for each record in the batch."""
        if self._transfer_executor is None:
            raise RuntimeError("Hidden-state source was not set up")
        tasks = []
        for record in records:
            client = self.clients[self._next_endpoint_index()]
            if client is None:  # pragma: no cover - _setup creates every client
                raise RuntimeError("Hidden-state source was not set up")
            tasks.append(
                asyncio.create_task(
                    self._worker(
                        client,
                        record,
                        self._transfer_executor,
                    )
                )
            )
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for result in results:
            if isinstance(result, BaseException):
                raise result
        return cast("list[HiddenStateResult]", results)

    async def _worker(
        self,
        client: openai.AsyncOpenAI,
        record: DatasetRecord,
        transfer_executor: ThreadPoolExecutor,
    ) -> HiddenStateResult:
        """Generate, transfer, and validate one sample with recovery."""
        description = (
            f"Hidden-state round trip failed for storage index {record.storage_index}"
        )

        async def generate_and_transfer() -> dict[str, torch.Tensor]:
            handle, transfer_params = await generate_hidden_states_async(
                client,
                self.model,
                build_client_item(record),
                timeout=self.request_timeout,
                max_retries=self.max_retries,
            )
            receipt = GenerationReceipt(handle, transfer_params)
            future = transfer_executor.submit(self._load_generated, record, receipt)
            while not future.done():  # noqa: ASYNC110 - keep request tasks running
                await asyncio.sleep(0.001)
            return future.result()

        return await self.generation_recovery.run_async(
            generate_and_transfer,
            description=description,
        )

    def close(self) -> None:
        """Close the lazily-created vLLM clients, if any."""
        if (
            all(client is None for client in self.clients)
            and self._runner is None
            and self._transfer_executor is None
        ):
            return

        if self._runner is None:
            self._runner = asyncio.Runner()
        for client in self.clients:
            if client is not None:
                self._runner.run(client.close())
        if self._transfer_executor is not None:
            self._transfer_executor.shutdown(wait=True, cancel_futures=True)
        self.clients = [None] * len(self.vllm_endpoints)
        self._transfer_executor = None
        self._is_setup = False
        self._runner.close()
        self._runner = None
