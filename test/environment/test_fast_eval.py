import os
os.environ['KERAS_BACKEND'] = 'torch'

import random
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pytest

from environment.caro import Board
import environment.fast_eval as eval_module
from environment.fast_eval import (
    WIN_SCORE,
    _score_move,
    _select_tactical_move,
    caro_evaluator,
)

class DummyInferenceProxy:
    """Lightweight replacement for BatchInferenceProxy during unit tests."""

    def __init__(self, network, max_batch_size: int = 8):
        self.network = network
        self.max_batch_size = max_batch_size

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @contextmanager
    def worker(self):
        yield


class StubMCTS:
    """Deterministic or policy-driven MCTS stub for fast evaluation tests."""

    def __init__(self, policy_fn):
        self.network = None
        self.policy_fn = policy_fn
        self.recorded_simulations = []

    def simulate(
        self,
        current_state,
        is_training: bool = False,
        valid_mask=None,
        num_simulations=None,
    ):
        assert is_training is False
        self.recorded_simulations.append(num_simulations)
        return self.policy_fn(current_state, valid_mask)


@pytest.fixture(autouse=True)
def mock_batch_proxy():
    with patch.object(eval_module, "BatchInferenceProxy", DummyInferenceProxy):
        yield


def test_score_move_caro_restricted_rules():
    board_size = 19
    own_board = np.zeros((board_size, board_size), dtype=bool)
    enemy_board = np.zeros((board_size, board_size), dtype=bool)

    # Setup: O X X X X . O -> placing X at col 5 creates 5-in-a-row blocked at both ends
    enemy_board[9, 0] = True
    own_board[9, 1:5] = True
    enemy_board[9, 6] = True

    assert _score_move(own_board, enemy_board, 9, 5, win_length=5, is_restricted=True) < WIN_SCORE
    assert _score_move(own_board, enemy_board, 9, 5, win_length=5, is_restricted=False) == WIN_SCORE

    # Open right end -> 5-in-a-row with 1 open end must win under Caro rules
    enemy_board[9, 6] = False
    assert _score_move(own_board, enemy_board, 9, 5, win_length=5, is_restricted=True) == WIN_SCORE

    # Overline (6-in-a-row) -> invalid win when is_restricted=True
    own_board[9, 6] = True
    assert _score_move(own_board, enemy_board, 9, 5, win_length=5, is_restricted=True) < WIN_SCORE


def test_select_tactical_move_priorities():
    env = Board(size=19, win_length=5, is_restricted=True)
    rng = random.Random(0)

    # 1. Empty board -> opens near center (9, 9)
    first_move = _select_tactical_move(env, rng, noise_scale=0.0)
    row, col = divmod(first_move, 19)
    assert 8 <= row <= 10 and 8 <= col <= 10

    # 2. Immediate win takes priority over blocking opponent's threat
    env.reset()
    for c in range(2, 6):
        env.state[0, 5 * 19 + c] = 1.0
        env.state[1, 10 * 19 + c] = 1.0
    env.current_player = 0

    win_move = _select_tactical_move(env, rng, noise_scale=0.0)
    assert win_move in (5 * 19 + 1, 5 * 19 + 6)

    # 3. Blocks opponent's immediate winning cell when no own win exists
    env.reset()
    for c in range(3, 7):
        env.state[0, 8 * 19 + c] = 1.0
    env.state[1, 8 * 19 + 2] = 1.0  # Left end blocked; col 7 is the only winning cell
    env.current_player = 1

    block_move = _select_tactical_move(env, rng, noise_scale=0.0)
    assert block_move == 8 * 19 + 7


def test_caro_evaluator_punishes_weak_model():
    env = Board(size=19, win_length=5, is_restricted=True)

    def weak_policy(state, valid_mask):
        # Always picks the first available cell from top-left
        policy = np.zeros(19 * 19, dtype=np.float32)
        for idx, is_legal in enumerate(valid_mask):
            if is_legal:
                policy[idx] = 1.0
                break
        return policy

    mcts = StubMCTS(weak_policy)
    stats = caro_evaluator(
        mcts=mcts,
        env=env,
        step_num=8,
        num_workers=4,
        eval_simulations=12,
        max_moves=120,
    )

    assert stats == {
        "win": 0,
        "lose": 8,
        "invalid": 0,
        "tie": 0,
        "win_percentage": 0.0,
    }
    assert all(sim == 12 for sim in mcts.recorded_simulations)


def test_caro_evaluator_handles_invalid_moves():
    env = Board(size=19, win_length=5, is_restricted=True)

    def invalid_policy(state, valid_mask):
        # Repeatedly selects cell 0, triggering ValueError once occupied
        policy = np.zeros(19 * 19, dtype=np.float32)
        policy[0] = 1.0
        return policy

    mcts = StubMCTS(invalid_policy)
    stats = caro_evaluator(
        mcts=mcts,
        env=env,
        step_num=4,
        use_valid_mask=False,
        num_workers=2,
        eval_simulations=None,
    )

    assert stats["invalid"] == 4
    assert stats["lose"] == 4
    assert stats["win"] == 0
    assert all(sim is None for sim in mcts.recorded_simulations)


def test_caro_evaluator_truncates_at_max_moves():
    env = Board(size=19, win_length=5, is_restricted=True)

    def random_legal_policy(state, valid_mask):
        return np.array(
            [random.random() if is_legal else -1.0 for is_legal in valid_mask],
            dtype=np.float32,
        )

    mcts = StubMCTS(random_legal_policy)
    stats = caro_evaluator(
        mcts=mcts,
        env=env,
        step_num=6,
        num_workers=3,
        max_moves=4,  # Too few moves to form 5-in-a-row -> must end in ties
    )

    assert stats["tie"] == 6
    assert stats["win"] == 0
    assert stats["lose"] == 0
    assert stats["win_percentage"] == 0.0


def test_caro_evaluator_smart_model_wins_games():
    env = Board(size=19, win_length=5, is_restricted=True)

    def tactical_policy(canonical_state, valid_mask):
        temp_env = Board(size=19, win_length=5, is_restricted=True)
        temp_env.state = canonical_state.clone()
        temp_env.current_player = 0
        chosen = _select_tactical_move(temp_env, random.Random(7), noise_scale=0.0)

        policy = np.zeros(19 * 19, dtype=np.float32)
        policy[chosen] = 1.0
        return policy

    mcts = StubMCTS(tactical_policy)
    stats = caro_evaluator(
        mcts=mcts,
        env=env,
        step_num=6,
        num_workers=3,
        max_moves=120,
    )

    assert stats["win"] + stats["lose"] + stats["tie"] == 6
    assert stats["invalid"] == 0
    assert stats["win"] >= 1
    assert stats["win_percentage"] == pytest.approx(stats["win"] / 6)