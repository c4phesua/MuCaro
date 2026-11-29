import os

os.environ["KERAS_BACKEND"] = "torch"

import math

import numpy as np
import pytest
import torch

from src.mcts.minmax import MinMaxStats
from src.mcts.node import Node
from src.mcts.tree import MCTS


# ==========================================
# 1. MOCK NETWORK
# ==========================================
class MockMuCaroNetwork:
    """Mock wrapper for MuCaroNetwork used to isolate MCTS logic during testing."""

    def __init__(self, action_space_size: int, custom_logits: torch.Tensor = None):
        self.action_space_size = action_space_size
        self.custom_logits = custom_logits

    def initial_inference(self, current_state, training=False):
        """Mock initial inference returning (hidden_state, policy_logits, value)."""
        batch_size = current_state.shape[0]
        hidden_state = torch.zeros((batch_size, 64))
        if self.custom_logits is not None:
            policy_logits = self.custom_logits.expand(batch_size, -1).clone()
        else:
            policy_logits = torch.zeros((batch_size, self.action_space_size))
        value = torch.tensor([[0.5]] * batch_size)

        return hidden_state, policy_logits, value

    def recurrent_inference(self, hidden_state, action, training=False):
        """Mock recurrent inference returning (next_hidden, reward, policy_logits, value)."""
        batch_size = hidden_state.shape[0]
        next_hidden = torch.ones((batch_size, 64))
        reward = torch.tensor([[1.0]] * batch_size)
        policy_logits = torch.zeros((batch_size, self.action_space_size))
        value = torch.tensor([[0.5]] * batch_size)

        return next_hidden, reward, policy_logits, value


# ==========================================
# 2. MCTS FIXTURE
# ==========================================
@pytest.fixture
def mcts_env():
    """Initialize a default MCTS test environment with action_space_size = 9."""
    action_space_size = 9
    mock_net = MockMuCaroNetwork(action_space_size)

    mcts = MCTS(
        network=mock_net,
        action_space_size=action_space_size,
    )
    return mcts, action_space_size


# ==========================================
# 3. NODE & INITIALIZATION TESTS
# ==========================================
def test_initialization(mcts_env):
    """Verify MCTS default hyperparameters and action space size."""
    mcts, action_space_size = mcts_env
    assert mcts.action_space_size == action_space_size
    assert math.isclose(mcts.root_dirichlet_alpha, 0.03, abs_tol=1e-3)
    assert mcts.gamma == 1.0


def test_node_slots_and_value():
    """Verify Node uses __slots__ (no __dict__) and computes mean value safely."""
    node = Node(action=4)
    assert not hasattr(node, "__dict__")
    assert node.action == 4
    assert node.children == {}
    assert node.value() == 0.0

    node.visit_count = 4
    node.value_sum = -2.0
    assert math.isclose(node.value(), -0.5, abs_tol=1e-6)


# ==========================================
# 4. UNIT TESTS FOR MCTS METHODS
# ==========================================
def test_cal_distribution(mcts_env):
    """Verify visit count normalization across lazily created root children."""
    mcts, action_space_size = mcts_env
    root = Node(action=-1)

    # Populate visit counts (total = 10 + 20 + 70 = 100)
    for action, visits in [(0, 10), (3, 20), (8, 70)]:
        child = Node(action=action)
        child.visit_count = visits
        root.children[action] = child

    dist = mcts.cal_distribution(root, num_simulations=100)

    assert len(dist) == action_space_size
    assert all(isinstance(p, np.float32) for p in dist)
    assert math.isclose(sum(dist), 1.0, abs_tol=1e-6)
    assert dist[0] == 0.1
    assert dist[3] == 0.2
    assert dist[8] == 0.7
    assert dist[1] == 0.0  # Unexpanded/unvisited action must have 0.0 probability


def test_add_exploration_noise_with_valid_mask(mcts_env):
    """Ensure Dirichlet noise is applied strictly to valid indices in children_priors."""
    np.random.seed(42)
    mcts, action_space_size = mcts_env
    root = Node(action=-1)

    valid_indices = [0, 2, 5, 8]
    mask = np.zeros(action_space_size, dtype=bool)
    mask[valid_indices] = True
    root.valid_mask = mask

    priors = np.zeros(action_space_size, dtype=np.float32)
    priors[valid_indices] = 1.0 / len(valid_indices)
    root.children_priors = priors.copy()

    mcts.add_exploration_noise(root)

    # Masked-out priors must remain strictly 0.0
    for i in range(action_space_size):
        if i not in valid_indices:
            assert root.children_priors[i] == 0.0

    # Valid priors must be perturbed and still sum to 1.0
    assert not np.allclose(root.children_priors[valid_indices], priors[valid_indices])
    assert math.isclose(float(root.children_priors.sum()), 1.0, abs_tol=1e-5)


def test_add_exploration_noise_without_mask(mcts_env):
    """Ensure Dirichlet noise perturbs all priors and preserves sum == 1.0 when mask is None."""
    np.random.seed(42)
    mcts, action_space_size = mcts_env
    root = Node(action=-1)
    root.valid_mask = None

    initial_priors = np.full(action_space_size, 1.0 / action_space_size, dtype=np.float32)
    root.children_priors = initial_priors.copy()

    mcts.add_exploration_noise(root)

    assert not np.allclose(root.children_priors, initial_priors)
    assert math.isclose(float(root.children_priors.sum()), 1.0, abs_tol=1e-5)


def test_ucb_scores_math_and_masking(mcts_env):
    """
    Verify vectorized UCB calculation for visited children, unvisited valid actions,
    and -inf assignment for masked-out actions.
    """
    mcts, action_space_size = mcts_env
    root = Node(action=-1)
    root.visit_count = 10
    root.valid_mask = np.array(
        [False, True, True, False, True, False, False, False, False], dtype=bool
    )
    root.children_priors = np.array(
        [0.0, 0.2, 0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32
    )
    minmax_norm = MinMaxStats(-1, 1)

    # Action 2 is visited; actions 1 and 4 are valid but not yet lazily expanded
    visited_child = Node(action=2)
    visited_child.visit_count = 4
    visited_child.reward = 1.0
    visited_child.value_sum = 2.0  # value() == 0.5 -> q_raw = 1.0 - 1.0 * 0.5 = 0.5
    root.children[2] = visited_child

    scores = mcts.ucb_scores(root, minmax_norm)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (action_space_size,)

    # Invalid actions must score -inf
    for idx, is_valid in enumerate(root.valid_mask):
        if not is_valid:
            assert np.isneginf(scores[idx])
        else:
            assert np.isfinite(scores[idx])

    # Verify exact math for visited (action 2) and unvisited (action 4)
    sqrt_n = math.sqrt(root.visit_count)
    c = math.log((root.visit_count + mcts.pb_c_base + 1) / mcts.pb_c_base) + mcts.pb_c_init

    expected_visited = minmax_norm.normalize(0.5) + c * 0.3 * (sqrt_n / (1 + 4))
    expected_unvisited = minmax_norm.normalize(0.0) + c * 0.5 * sqrt_n

    assert math.isclose(float(scores[2]), expected_visited, rel_tol=1e-5)
    assert math.isclose(float(scores[4]), expected_unvisited, rel_tol=1e-5)


def test_select_child_lazy_allocation_and_reuse(mcts_env):
    """Verify select_child lazily allocates only the chosen Node and reuses it afterward."""
    mcts, action_space_size = mcts_env
    minmax_norm = MinMaxStats(-1, 1)

    root = Node(action=-1)
    root.visit_count = 1
    priors = np.full(action_space_size, 0.01, dtype=np.float32)
    priors[3] = 0.92
    root.children_priors = priors

    assert len(root.children) == 0

    # First selection: lazily creates Node(action=3)
    first_selected = mcts.select_child(root, minmax_norm)
    assert first_selected.action == 3
    assert first_selected.visit_count == 0
    assert list(root.children.keys()) == [3]
    assert root.children[3] is first_selected

    # Give action 3 a strong positive Q-value so it stays optimal on the next selection
    first_selected.visit_count = 1
    first_selected.reward = 1.0
    first_selected.value_sum = -1.0

    second_selected = mcts.select_child(root, minmax_norm)
    assert second_selected is first_selected
    assert len(root.children) == 1


# ==========================================
# 5. END-TO-END SIMULATION TESTS
# ==========================================
def test_full_simulate_workflow_without_mask(mcts_env):
    """Verify full MCTS simulation when valid_mask is omitted (None)."""
    mcts, action_space_size = mcts_env
    dummy_state = torch.zeros((2, 3, 3))

    pi_distribution = mcts.simulate(
        current_state=dummy_state,
        valid_mask=None,
        num_simulations=50,
        is_training=True,
    )

    assert len(pi_distribution) == action_space_size
    assert math.isclose(sum(pi_distribution), 1.0, abs_tol=1e-5)
    assert all(prob >= 0.0 for prob in pi_distribution)


@pytest.mark.parametrize("is_training", [True, False])
def test_simulate_with_valid_mask_blocks_invalid_actions(mcts_env, is_training):
    """
    Verify masked actions receive 0.0 probability in both training
    (with Dirichlet noise) and evaluation modes.
    """
    mcts, action_space_size = mcts_env
    dummy_state = torch.zeros((2, 3, 3))

    # Only actions 0, 4, and 8 are legal
    valid_mask = [True, False, False, False, True, False, False, False, True]

    pi_distribution = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=60,
        is_training=is_training,
    )

    assert len(pi_distribution) == action_space_size
    assert math.isclose(sum(pi_distribution), 1.0, abs_tol=1e-5)

    for action_idx, is_valid in enumerate(valid_mask):
        if not is_valid:
            assert pi_distribution[action_idx] == 0.0, (
                f"Invalid action {action_idx} received non-zero visits: {pi_distribution[action_idx]}"
            )


def test_simulate_mask_overrides_overwhelming_prior_logits():
    """
    Ensure valid_mask suppresses occupied cells even when the network outputs
    extreme logits (+100.0) for those invalid actions.
    """
    action_space_size = 9
    biased_logits = torch.tensor([[0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0]])
    mock_net = MockMuCaroNetwork(action_space_size, custom_logits=biased_logits)
    mcts = MCTS(network=mock_net, action_space_size=action_space_size)

    valid_mask = [True, False, True, True, True, True, True, False, True]
    dummy_state = torch.zeros((2, 3, 3))

    pi_distribution = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=50,
        is_training=False,
    )

    assert pi_distribution[1] == 0.0
    assert pi_distribution[7] == 0.0
    assert math.isclose(sum(pi_distribution), 1.0, abs_tol=1e-5)


def test_simulate_single_valid_action_forced_move(mcts_env):
    """Ensure 100% of simulations go to the sole remaining legal action without NaNs."""
    mcts, action_space_size = mcts_env
    dummy_state = torch.zeros((2, 3, 3))

    valid_mask = [False] * action_space_size
    forced_action = 5
    valid_mask[forced_action] = True

    pi_distribution = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=30,
        is_training=True,
    )

    assert not any(math.isnan(p) for p in pi_distribution)
    assert pi_distribution[forced_action] == 1.0
    assert sum(pi_distribution) == 1.0


def test_simulate_accepts_int_and_numpy_masks(mcts_env):
    """Verify valid_mask handles 0/1 integer lists and NumPy boolean arrays."""
    mcts, _ = mcts_env
    dummy_state = torch.zeros((2, 3, 3))

    # 1. Integer list mask (0/1)
    int_mask = [1, 0, 0, 1, 0, 0, 1, 0, 0]
    pi_int = mcts.simulate(dummy_state, valid_mask=int_mask, num_simulations=20, is_training=False)
    assert math.isclose(sum(pi_int), 1.0, abs_tol=1e-5)
    assert all(pi_int[i] == 0.0 for i, m in enumerate(int_mask) if m == 0)

    # 2. NumPy boolean array mask
    np_mask = np.array([False, True, False, False, True, False, False, True, False], dtype=bool)
    pi_np = mcts.simulate(dummy_state, valid_mask=np_mask, num_simulations=20, is_training=False)
    assert math.isclose(sum(pi_np), 1.0, abs_tol=1e-5)
    assert all(pi_np[i] == 0.0 for i, m in enumerate(np_mask) if not m)


def test_simulate_validation(mcts_env):
    """Verify ValueError is raised when num_simulations <= 0."""
    mcts, _ = mcts_env
    dummy_state = torch.zeros((2, 3, 3))

    with pytest.raises(ValueError, match="Number of simulation must greater than 0"):
        mcts.simulate(dummy_state, num_simulations=0)


@pytest.mark.parametrize(
    "valid_mask",
    [
        # Early game: 2 occupied cells, 7 empty cells
        [True, True, False, True, True, True, False, True, True],
        # Mid game: 5 occupied cells, 4 empty cells
        [False, True, False, True, False, False, True, False, True],
        # Endgame: 7 occupied cells, 2 empty cells
        [False, False, True, False, False, False, False, True, False],
    ],
)
def test_policy_strictly_zero_on_false_mask_across_game_phases(valid_mask):
    """
    Verify that across early, mid, and endgame board states with random network logits,
    every False position in valid_mask yields an exact 0.0 probability in the returned policy.
    """
    torch.manual_seed(42)
    action_space_size = 9
    random_logits = torch.randn((1, action_space_size))
    mock_net = MockMuCaroNetwork(action_space_size, custom_logits=random_logits)
    mcts = MCTS(network=mock_net, action_space_size=action_space_size)

    dummy_state = torch.zeros((2, 3, 3))
    policy = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=80,
        is_training=True,
    )

    assert len(policy) == action_space_size
    assert math.isclose(sum(policy), 1.0, abs_tol=1e-5)

    for idx, is_legal in enumerate(valid_mask):
        if not is_legal:
            assert policy[idx] == 0.0, f"Expected 0.0 at masked index {idx}, got {policy[idx]}"
        else:
            assert policy[idx] >= 0.0


def test_policy_zero_on_false_mask_under_full_exploration_noise(mcts_env):
    """
    Ensure Dirichlet exploration noise never leaks into masked positions,
    even when root_exploration_fraction is set to 1.0 (100% noise).
    """
    mcts, action_space_size = mcts_env
    mcts.root_exploration_fraction = 1.0
    mcts.root_dirichlet_alpha = 1.0

    valid_mask = [False, True, False, True, False, True, False, True, False]
    dummy_state = torch.zeros((2, 3, 3))

    policy = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=60,
        is_training=True,
    )

    assert math.isclose(sum(policy), 1.0, abs_tol=1e-5)
    for idx, is_legal in enumerate(valid_mask):
        if not is_legal:
            assert policy[idx] == 0.0


def test_policy_zero_on_false_mask_when_valid_logits_are_strongly_negative():
    """
    Verify masking works cleanly without NaN or probability leakage even when
    legal actions have strongly negative logits (-50.0) and illegal actions have +10.0.
    """
    action_space_size = 9
    valid_mask = [True, False, False, False, True, False, False, False, False]

    logits = torch.full((1, action_space_size), 10.0)
    logits[0, 0] = -50.0
    logits[0, 4] = -50.0

    mock_net = MockMuCaroNetwork(action_space_size, custom_logits=logits)
    mcts = MCTS(network=mock_net, action_space_size=action_space_size)
    dummy_state = torch.zeros((2, 3, 3))

    policy = mcts.simulate(
        current_state=dummy_state,
        valid_mask=valid_mask,
        num_simulations=40,
        is_training=False,
    )

    assert not any(math.isnan(p) for p in policy)
    assert math.isclose(policy[0] + policy[4], 1.0, abs_tol=1e-5)
    for idx, is_legal in enumerate(valid_mask):
        if not is_legal:
            assert policy[idx] == 0.0