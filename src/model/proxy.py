from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
import threading
import time
from typing import Deque, List, Optional, Tuple

import torch


class BatchInferenceProxy:
    def __init__(self, network, max_batch_size: int = 16, max_wait_ms: float = 1.0):
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be > 0, got {max_batch_size}")
        if max_wait_ms < 0:
            raise ValueError(f"max_wait_ms must be >= 0, got {max_wait_ms}")

        self.network = network
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0

        self._cond = threading.Condition()
        self._init_queue: Deque[Tuple[torch.Tensor, Future]] = deque()
        self._rec_queue: Deque[Tuple[torch.Tensor, torch.Tensor, Future]] = deque()
        self._init_samples = 0
        self._rec_samples = 0
        self._active_workers = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def __enter__(self):
        with self._cond:
            if self._running or self._thread is not None:
                raise RuntimeError("BatchInferenceProxy is already running.")
            self._running = True
            self._thread = threading.Thread(
                target=self._loop,
                name="BatchInferenceProxy",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        with self._cond:
            self._running = False
            thread = self._thread
            self._cond.notify_all()
        if thread is not None:
            thread.join()
        with self._cond:
            self._thread = None

    @contextmanager
    def worker(self):
        with self._cond:
            self._active_workers += 1
        try:
            yield
        finally:
            with self._cond:
                self._active_workers -= 1
                self._cond.notify_all()

    def initial_inference(self, observation: torch.Tensor, training: bool = False):
        if observation.ndim == 0 or observation.shape[0] == 0:
            raise ValueError(
                f"observation must have a non-empty batch dimension, got {tuple(observation.shape)}"
            )

        fut = Future()
        with self._cond:
            if not self._running:
                raise RuntimeError("BatchInferenceProxy is not running. Use it inside a 'with' block.")
            self._init_queue.append((observation, fut))
            self._init_samples += observation.shape[0]
            self._cond.notify()
        return fut.result()

    def recurrent_inference(
        self,
        hidden_state: torch.Tensor,
        action: torch.Tensor,
        training: bool = False,
    ):
        if hidden_state.ndim == 0 or hidden_state.shape[0] == 0:
            raise ValueError(
                f"hidden_state must have a non-empty batch dimension, got {tuple(hidden_state.shape)}"
            )
        if action.ndim == 0 or action.shape[0] != hidden_state.shape[0]:
            raise ValueError(
                f"action batch size {tuple(action.shape)} must match hidden_state {tuple(hidden_state.shape)}"
            )

        fut = Future()
        with self._cond:
            if not self._running:
                raise RuntimeError("BatchInferenceProxy is not running. Use it inside a 'with' block.")
            self._rec_queue.append((hidden_state, action, fut))
            self._rec_samples += hidden_state.shape[0]
            self._cond.notify()
        return fut.result()

    def _pending_count(self) -> int:
        return len(self._init_queue) + len(self._rec_queue)

    def _should_flush_now(self) -> bool:
        if self._active_workers <= 0:
            return True
        if self._pending_count() >= self._active_workers:
            return True
        return (
            self._init_samples >= self.max_batch_size
            or self._rec_samples >= self.max_batch_size
        )

    def _pop_batch(self, queue: Deque) -> Tuple[List, int]:
        batch = []
        total_samples = 0
        while queue:
            sample_count = queue[0][0].shape[0]
            if batch and total_samples + sample_count > self.max_batch_size:
                break
            batch.append(queue.popleft())
            total_samples += sample_count
        return batch, total_samples

    def _loop(self):
        while True:
            with self._cond:
                while self._running and self._pending_count() == 0:
                    self._cond.wait()

                if not self._running and self._pending_count() == 0:
                    break

                if self._running and not self._should_flush_now() and self.max_wait_s > 0:
                    deadline = time.monotonic() + self.max_wait_s
                    while self._running and not self._should_flush_now():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._cond.wait(timeout=remaining)

                init_batch, init_popped = self._pop_batch(self._init_queue)
                self._init_samples -= init_popped

                rec_batch, rec_popped = self._pop_batch(self._rec_queue)
                self._rec_samples -= rec_popped

            if init_batch:
                self._run_init_batch(init_batch)
            if rec_batch:
                self._run_rec_batch(rec_batch)

    @torch.inference_mode()
    def _run_init_batch(self, batch: List[Tuple[torch.Tensor, Future]]):
        try:
            if len(batch) == 1:
                obs, fut = batch[0]
                fut.set_result(self.network.initial_inference(obs, training=False))
                return

            obs = torch.cat([item[0] for item in batch], dim=0)
            hidden, policy, value = self.network.initial_inference(obs, training=False)

            offset = 0
            for item_obs, fut in batch:
                end = offset + item_obs.shape[0]
                # Clone hidden_state so each MCTS node does not pin the full batch buffer
                fut.set_result((
                    hidden[offset:end].clone(),
                    policy[offset:end],
                    value[offset:end],
                ))
                offset = end
        except Exception as e:
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(e)

    @torch.inference_mode()
    def _run_rec_batch(self, batch: List[Tuple[torch.Tensor, torch.Tensor, Future]]):
        try:
            if len(batch) == 1:
                hidden_in, action, fut = batch[0]
                fut.set_result(self.network.recurrent_inference(hidden_in, action, training=False))
                return

            hidden_in = torch.cat([item[0] for item in batch], dim=0)
            actions = torch.cat([item[1] for item in batch], dim=0)
            next_hidden, reward, policy, value = self.network.recurrent_inference(
                hidden_in, actions, training=False
            )

            offset = 0
            for item_h, _, fut in batch:
                end = offset + item_h.shape[0]
                fut.set_result((
                    next_hidden[offset:end].clone(),
                    reward[offset:end],
                    policy[offset:end],
                    value[offset:end],
                ))
                offset = end
        except Exception as e:
            for _, _, fut in batch:
                if not fut.done():
                    fut.set_exception(e)