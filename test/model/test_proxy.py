import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

# Adjust the import path to match your project structure
from src.model.proxy import BatchInferenceProxy


# ==========================================
# 1. MOCK NETWORK
# ==========================================
class MockBatchNetwork:
    """
    Deterministic mock network that records batch sizes, training flags,
    and inference_mode status while deriving outputs uniquely from inputs.
    """

    def __init__(self, hidden_dim: int = 8, action_space_size: int = 9, delay_s: float = 0.0):
        self.hidden_dim = hidden_dim
        self.action_space_size = action_space_size
        self.delay_s = delay_s

        self.init_batch_sizes = []
        self.rec_batch_sizes = []
        self.training_flags = []
        self.inference_mode_flags = []

        self.fail_next_init = False
        self.fail_next_rec = False

    def initial_inference(self, observation: torch.Tensor, training: bool = False):
        self.init_batch_sizes.append(observation.shape[0])
        self.training_flags.append(training)
        self.inference_mode_flags.append(torch.is_inference_mode_enabled())

        if self.delay_s > 0:
            time.sleep(self.delay_s)

        if self.fail_next_init:
            self.fail_next_init = False
            raise RuntimeError("Simulated initial_inference failure")

        # Unique deterministic outputs tied to each sample's first element
        keys = observation.reshape(observation.shape[0], -1)[:, :1]
        hidden = keys.expand(-1, self.hidden_dim) * 2.0
        policy = keys.expand(-1, self.action_space_size) + 10.0
        value = keys * -0.5
        return hidden, policy, value

    def recurrent_inference(self, hidden_state: torch.Tensor, action: torch.Tensor, training: bool = False):
        self.rec_batch_sizes.append(hidden_state.shape[0])
        self.training_flags.append(training)
        self.inference_mode_flags.append(torch.is_inference_mode_enabled())

        if self.delay_s > 0:
            time.sleep(self.delay_s)

        if self.fail_next_rec:
            self.fail_next_rec = False
            raise RuntimeError("Simulated recurrent_inference failure")

        # Unique deterministic outputs tied to both hidden_state and action
        h_keys = hidden_state[:, :1]
        a_keys = action.reshape(-1, 1).to(hidden_state.dtype)
        next_hidden = hidden_state + a_keys
        reward = a_keys * 0.25
        policy = (h_keys + a_keys).expand(-1, self.action_space_size)
        value = h_keys - a_keys
        return next_hidden, reward, policy, value


# ==========================================
# 2. BASIC & CONTRACT TESTS
# ==========================================
def test_single_initial_and_recurrent_inference():
    """Verify output shapes, values, inference_mode, and training=False forwarding."""
    net = MockBatchNetwork(hidden_dim=8, action_space_size=9)

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=1.0) as proxy:
        with proxy.worker():
            obs = torch.full((1, 2, 3, 3), 3.0)
            hidden, policy, value = proxy.initial_inference(obs, training=True)

            assert hidden.shape == (1, 8)
            assert policy.shape == (1, 9)
            assert value.shape == (1, 1)
            assert torch.allclose(hidden, torch.full((1, 8), 6.0))
            assert torch.allclose(policy, torch.full((1, 9), 13.0))
            assert torch.allclose(value, torch.full((1, 1), -1.5))

            action = torch.tensor([4], dtype=torch.long)
            next_hidden, reward, rec_policy, rec_value = proxy.recurrent_inference(
                hidden, action, training=True
            )

            assert next_hidden.shape == (1, 8)
            assert reward.shape == (1, 1)
            assert rec_policy.shape == (1, 9)
            assert rec_value.shape == (1, 1)
            assert torch.allclose(next_hidden, torch.full((1, 8), 10.0))
            assert torch.allclose(reward, torch.full((1, 1), 1.0))
            assert torch.allclose(rec_policy, torch.full((1, 9), 10.0))
            assert torch.allclose(rec_value, torch.full((1, 1), 2.0))

    assert net.init_batch_sizes == [1]
    assert net.rec_batch_sizes == [1]
    assert all(flag is False for flag in net.training_flags)
    assert all(flag is True for flag in net.inference_mode_flags)


def test_context_manager_shutdown_and_reuse():
    """Verify background thread terminates cleanly on exit and can be re-entered."""
    net = MockBatchNetwork()
    proxy = BatchInferenceProxy(net, max_batch_size=4, max_wait_ms=1.0)

    with proxy:
        assert proxy._thread is not None
        assert proxy._thread.is_alive()
        with proxy.worker():
            proxy.initial_inference(torch.ones((1, 2, 3, 3)))

    assert proxy._thread is None

    # Re-entering the same proxy instance must start a fresh thread cleanly
    with proxy:
        assert proxy._thread is not None
        assert proxy._thread.is_alive()
        with proxy.worker():
            h, _, _ = proxy.initial_inference(torch.full((1, 2, 3, 3), 2.0))
            assert torch.allclose(h, torch.full((1, 8), 4.0))

    assert proxy._thread is None
    assert len(net.init_batch_sizes) == 2


# ==========================================
# 3. CONCURRENCY & BATCHING TESTS
# ==========================================
def test_concurrent_initial_inference_batches_and_routes_correctly():
    """All concurrent workers must be batched together and receive their exact outputs."""
    num_workers = 6
    net = MockBatchNetwork(hidden_dim=8, action_space_size=9)
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int):
        val = float(worker_id + 1)
        obs = torch.full((1, 2, 3, 3), val)
        with proxy.worker():
            barrier.wait()
            hidden, policy, value = proxy.initial_inference(obs)
        return val, hidden, policy, value

    with BatchInferenceProxy(net, max_batch_size=16, max_wait_ms=100.0) as proxy:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(run_worker, range(num_workers)))

    # With active_workers == 6 and generous max_wait_ms, all 6 combine into 1 batch
    assert net.init_batch_sizes == [num_workers]

    for val, hidden, policy, value in results:
        assert torch.allclose(hidden, torch.full((1, 8), val * 2.0))
        assert torch.allclose(policy, torch.full((1, 9), val + 10.0))
        assert torch.allclose(value, torch.full((1, 1), val * -0.5))


def test_concurrent_recurrent_inference_batches_and_routes_correctly():
    """Concurrent recurrent calls must batch cleanly and preserve per-worker alignment."""
    num_workers = 6
    net = MockBatchNetwork(hidden_dim=8, action_space_size=9)
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int):
        h_val = float((worker_id + 1) * 10)
        act_val = worker_id
        hidden_in = torch.full((1, 8), h_val)
        action = torch.tensor([act_val], dtype=torch.long)
        with proxy.worker():
            barrier.wait()
            out = proxy.recurrent_inference(hidden_in, action)
        return h_val, act_val, out

    with BatchInferenceProxy(net, max_batch_size=16, max_wait_ms=100.0) as proxy:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(run_worker, range(num_workers)))

    assert net.rec_batch_sizes == [num_workers]

    for h_val, act_val, (next_h, reward, policy, value) in results:
        assert torch.allclose(next_h, torch.full((1, 8), h_val + act_val))
        assert torch.allclose(reward, torch.full((1, 1), act_val * 0.25))
        assert torch.allclose(policy, torch.full((1, 9), h_val + act_val))
        assert torch.allclose(value, torch.full((1, 1), h_val - act_val))


def test_max_batch_size_cap_is_enforced():
    """No single network call may exceed max_batch_size even under heavy contention."""
    num_workers = 10
    max_batch_size = 4
    net = MockBatchNetwork(delay_s=0.005)
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int):
        obs = torch.full((1, 2, 3, 3), float(worker_id))
        with proxy.worker():
            barrier.wait()
            hidden, _, _ = proxy.initial_inference(obs)
        return worker_id, hidden

    with BatchInferenceProxy(net, max_batch_size=max_batch_size, max_wait_ms=50.0) as proxy:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            results = list(pool.map(run_worker, range(num_workers)))

    assert max(net.init_batch_sizes) <= max_batch_size
    assert sum(net.init_batch_sizes) == num_workers

    for worker_id, hidden in results:
        assert torch.allclose(hidden, torch.full((1, 8), float(worker_id) * 2.0))


def test_mixed_initial_and_recurrent_requests_concurrently():
    """Verify initial and recurrent queues drain concurrently without cross-talk or deadlock."""
    num_per_type = 4
    total_workers = num_per_type * 2
    net = MockBatchNetwork()
    barrier = threading.Barrier(total_workers)

    def run_worker(worker_id: int):
        with proxy.worker():
            barrier.wait()
            if worker_id < num_per_type:
                val = float(worker_id + 1)
                h, _, _ = proxy.initial_inference(torch.full((1, 2, 3, 3), val))
                return ("init", val, h)
            else:
                act = worker_id
                h_in = torch.full((1, 8), 5.0)
                nh, r, _, _ = proxy.recurrent_inference(h_in, torch.tensor([act], dtype=torch.long))
                return ("rec", act, nh, r)

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=50.0) as proxy:
        with ThreadPoolExecutor(max_workers=total_workers) as pool:
            results = list(pool.map(run_worker, range(total_workers)))

    assert sum(net.init_batch_sizes) == num_per_type
    assert sum(net.rec_batch_sizes) == num_per_type

    for res in results:
        if res[0] == "init":
            _, val, h = res
            assert torch.allclose(h, torch.full((1, 8), val * 2.0))
        else:
            _, act, nh, r = res
            assert torch.allclose(nh, torch.full((1, 8), 5.0 + act))
            assert torch.allclose(r, torch.full((1, 1), act * 0.25))


# ==========================================
# 4. SCHEDULING & TIMEOUT TESTS
# ==========================================
def test_worker_exit_immediately_unblocks_remaining_worker():
    """
    When active workers drop to match pending count, proxy must flush immediately
    instead of waiting for max_wait_ms.
    """
    net = MockBatchNetwork()
    both_entered = threading.Barrier(2)
    req_submitted = threading.Event()

    def active_worker():
        with proxy.worker():
            both_entered.wait()
            t0 = time.monotonic()
            req_submitted.set()
            proxy.initial_inference(torch.ones((1, 2, 3, 3)))
            return time.monotonic() - t0

    def exiting_worker():
        with proxy.worker():
            both_entered.wait()
            req_submitted.wait()
            time.sleep(0.03)
        # Exiting here decrements _active_workers to 1 and notifies _cond

    # Huge max_wait_ms (2s) so failure to wake up immediately is unmistakable
    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=2000.0) as proxy:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_active = pool.submit(active_worker)
            f_exiting = pool.submit(exiting_worker)
            elapsed = f_active.result(timeout=5.0)
            f_exiting.result(timeout=5.0)

    assert elapsed < 0.5, f"Expected immediate flush on worker exit, took {elapsed:.3f}s"


def test_max_wait_ms_flushes_partial_batch():
    """A partial batch must flush after max_wait_ms even if other workers stay idle."""
    net = MockBatchNetwork()
    both_entered = threading.Barrier(2)
    done_event = threading.Event()

    def busy_worker():
        with proxy.worker():
            both_entered.wait()
            t0 = time.monotonic()
            proxy.initial_inference(torch.ones((1, 2, 3, 3)))
            elapsed = time.monotonic() - t0
            done_event.set()
            return elapsed

    def idle_worker():
        with proxy.worker():
            both_entered.wait()
            done_event.wait(timeout=2.0)

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=30.0) as proxy:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_busy = pool.submit(busy_worker)
            f_idle = pool.submit(idle_worker)
            elapsed = f_busy.result(timeout=2.0)
            f_idle.result(timeout=2.0)

    assert 0.02 <= elapsed < 0.5


# ==========================================
# 5. ERROR PROPAGATION & RESILIENCE TESTS
# ==========================================
def test_exception_propagates_to_all_waiters_and_proxy_recovers():
    """
    An exception during inference must propagate to all futures in the failed batch
    without killing the background thread, allowing subsequent calls to succeed.
    """
    net = MockBatchNetwork()
    barrier = threading.Barrier(2)

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=50.0) as proxy:
        # 1. Fail an initial_inference batch of 2 workers
        net.fail_next_init = True

        def call_init(idx: int):
            with proxy.worker():
                barrier.wait()
                return proxy.initial_inference(torch.full((1, 2, 3, 3), float(idx)))

        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(call_init, i) for i in range(2)]
            for f in futs:
                with pytest.raises(RuntimeError, match="Simulated initial_inference failure"):
                    f.result(timeout=2.0)

        # 2. Fail a recurrent_inference call
        net.fail_next_rec = True
        with proxy.worker():
            with pytest.raises(RuntimeError, match="Simulated recurrent_inference failure"):
                proxy.recurrent_inference(torch.zeros((1, 8)), torch.tensor([0], dtype=torch.long))

        # 3. Proxy background thread must still be alive and serving valid requests
        with proxy.worker():
            hidden, _, _ = proxy.initial_inference(torch.full((1, 2, 3, 3), 7.0))
            assert torch.allclose(hidden, torch.full((1, 8), 14.0))

            next_h, _, _, _ = proxy.recurrent_inference(hidden, torch.tensor([3], dtype=torch.long))
            assert torch.allclose(next_h, torch.full((1, 8), 17.0))


# ==========================================
# 6. VALIDATION, MEMORY & VARIABLE BATCH TESTS
# ==========================================
def test_invalid_init_params_raise_value_error():
    net = MockBatchNetwork()
    with pytest.raises(ValueError, match="max_batch_size"):
        BatchInferenceProxy(net, max_batch_size=0)
    with pytest.raises(ValueError, match="max_wait_ms"):
        BatchInferenceProxy(net, max_wait_ms=-1.0)


def test_calling_outside_context_or_double_enter_raises():
    net = MockBatchNetwork()
    proxy = BatchInferenceProxy(net)

    with pytest.raises(RuntimeError, match="not running"):
        proxy.initial_inference(torch.ones((1, 2, 3, 3)))

    with pytest.raises(RuntimeError, match="not running"):
        proxy.recurrent_inference(torch.ones((1, 8)), torch.tensor([0], dtype=torch.long))

    with proxy:
        with pytest.raises(RuntimeError, match="already running"):
            with proxy:
                pass


def test_variable_batch_sizes_per_request():
    """Requests with batch_size > 1 must be sliced accurately without index drift."""
    net = MockBatchNetwork(hidden_dim=8, action_space_size=9)
    barrier = threading.Barrier(2)

    def submit_batch(vals):
        obs = torch.stack([torch.full((2, 3, 3), float(v)) for v in vals], dim=0)
        with proxy.worker():
            barrier.wait()
            hidden, _, _ = proxy.initial_inference(obs)
        return vals, hidden

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=100.0) as proxy:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(submit_batch, [1, 2, 3])
            f2 = pool.submit(submit_batch, [10, 20])
            vals1, h1 = f1.result(timeout=2.0)
            vals2, h2 = f2.result(timeout=2.0)

    assert net.init_batch_sizes == [5]
    assert h1.shape == (3, 8)
    assert h2.shape == (2, 8)
    for i, v in enumerate(vals1):
        assert torch.allclose(h1[i], torch.full((8,), float(v) * 2.0))
    for i, v in enumerate(vals2):
        assert torch.allclose(h2[i], torch.full((8,), float(v) * 2.0))


def test_returned_hidden_states_do_not_pin_batch_storage():
    """Cloned hidden states must own compact storage rather than referencing the full batch."""
    num_workers = 4
    net = MockBatchNetwork(hidden_dim=8, action_space_size=9)
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int):
        obs = torch.full((1, 2, 3, 3), float(worker_id + 1))
        with proxy.worker():
            barrier.wait()
            hidden, _, _ = proxy.initial_inference(obs)
        return hidden

    with BatchInferenceProxy(net, max_batch_size=8, max_wait_ms=100.0) as proxy:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            hiddens = list(pool.map(run_worker, range(num_workers)))

    assert net.init_batch_sizes == [num_workers]
    expected_bytes = hiddens[0].numel() * hiddens[0].element_size()
    for h in hiddens:
        assert h.untyped_storage().nbytes() == expected_bytes
