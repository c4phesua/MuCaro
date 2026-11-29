import copy
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from environment.caro import Board
from mcts.tree import MCTS
from model.proxy import BatchInferenceProxy

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
WIN_SCORE = 1_000_000


def _score_move(
    own_board: np.ndarray,
    enemy_board: np.ndarray,
    row: int,
    col: int,
    win_length: int,
    is_restricted: bool,
) -> int:
    """Evaluate tactical threat value of placing a stone at (row, col)."""
    board_size = own_board.shape[0]
    total_score = 0
    open_threes = 0
    fours = 0

    for dr, dc in DIRECTIONS:
        count = 1
        blocked_ends = 0
        open_ends = 0

        for sign in (1, -1):
            for step in range(1, win_length + 1):
                nr = row + sign * step * dr
                nc = col + sign * step * dc
                if not (0 <= nr < board_size and 0 <= nc < board_size):
                    break
                if own_board[nr, nc]:
                    count += 1
                elif enemy_board[nr, nc]:
                    blocked_ends += 1
                    break
                else:
                    open_ends += 1
                    break

        is_win = (
            (count == win_length and blocked_ends < 2)
            if is_restricted
            else (count >= win_length)
        )
        if is_win:
            return WIN_SCORE

        if open_ends == 0:
            continue

        if count == win_length - 1:
            total_score += 50_000 if open_ends == 2 else 4_000
            fours += 1
        elif count == win_length - 2:
            if open_ends == 2:
                total_score += 1_000
                open_threes += 1
            else:
                total_score += 100
        elif count == win_length - 3:
            total_score += 30 if open_ends == 2 else 5

    # Bonus for double threats (4-3 or double open-3)
    if fours >= 2 or (fours >= 1 and open_threes >= 1):
        total_score += 30_000
    elif open_threes >= 2:
        total_score += 10_000

    return total_score


def _select_tactical_move(
    env: Board,
    rng: random.Random,
    noise_scale: float = 0.15,
) -> int:
    """Select a fast, Caro-aware tactical move for the benchmark opponent."""
    board_size = env.size
    win_length = env.m
    is_restricted = env.is_restricted
    bot_player = env.current_player

    state_np = env.state.detach().cpu().numpy().reshape(2, board_size, board_size)
    own_board = state_np[bot_player] > 0.5
    enemy_board = state_np[1 - bot_player] > 0.5
    occupied = own_board | enemy_board

    occupied_coords = np.argwhere(occupied)
    if len(occupied_coords) == 0:
        center = board_size // 2
        row = center + rng.randint(-1, 1)
        col = center + rng.randint(-1, 1)
        return row * board_size + col

    # Search only empty cells within a 2-cell radius of existing stones
    candidate_mask = np.zeros((board_size, board_size), dtype=bool)
    for r, c in occupied_coords:
        candidate_mask[
            max(0, r - 2) : min(board_size, r + 3),
            max(0, c - 2) : min(board_size, c + 3),
        ] = True
    candidate_mask &= ~occupied

    candidates = np.argwhere(candidate_mask)
    if len(candidates) == 0:
        empty_indices = np.flatnonzero(~occupied)
        return int(rng.choice(empty_indices))

    best_move = -1
    best_score = -1.0

    for r, c in candidates:
        row, col = int(r), int(c)
        move_idx = row * board_size + col

        attack_score = _score_move(own_board, enemy_board, row, col, win_length, is_restricted)
        if attack_score >= WIN_SCORE:
            return move_idx

        defend_score = _score_move(enemy_board, own_board, row, col, win_length, is_restricted)
        if defend_score >= WIN_SCORE:
            score = 900_000.0
        elif defend_score >= 50_000:
            score = max(float(attack_score), 450_000.0)
        else:
            jitter = 1.0 + rng.uniform(-noise_scale, noise_scale)
            score = (attack_score * 1.1 + defend_score) * jitter

        if score > best_score:
            best_score = score
            best_move = move_idx

    return best_move


@torch.inference_mode()
def caro_evaluator(
    mcts: MCTS,
    env: Board,
    step_num: int,
    use_valid_mask: bool = True,
    num_workers: int = 8,
    eval_simulations: Optional[int] = 16,
    max_moves: int = 120,
    noise_scale: float = 0.15,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Fast parallel evaluator for 19x19 Caro:
    - Batches MCTS leaf evaluations across worker threads via BatchInferenceProxy.
    - Uses a rule-aware tactical opponent (respecting `env.is_restricted`) that punishes
      weak models within ~10-15 moves instead of dragging out random games.
    - Caps drawn games early at `max_moves`.
    """
    workers = min(num_workers, max(1, step_num))

    def _play_single_game(
        game_idx: int,
        worker_env: Board,
        worker_mcts: MCTS,
    ) -> Tuple[str, bool]:
        rng = random.Random(seed + game_idx)
        state_info = worker_env.reset()
        current_state = state_info["next_state"]
        done = False
        model_player = game_idx % 2
        move_count = 0

        sim_kwargs = {"is_training": False}
        if eval_simulations is not None:
            sim_kwargs["num_simulations"] = eval_simulations

        while not done and move_count < max_moves:
            if worker_env.current_player == model_player:
                legal_mask = worker_env.get_legal_mask() if use_valid_mask else None
                policy = worker_mcts.simulate(
                    current_state=current_state,
                    valid_mask=legal_mask,
                    **sim_kwargs,
                )
                action = int(np.argmax(policy))
                try:
                    state_info = worker_env.play(action)
                except ValueError:
                    return "lose", True
            else:
                action = _select_tactical_move(worker_env, rng, noise_scale=noise_scale)
                state_info = worker_env.play(action)

            current_state = state_info["next_state"]
            done = state_info["done"]
            move_count += 1

        if not done or state_info["winner"] == -1:
            return "tie", False
        if state_info["winner"] == model_player:
            return "win", False
        return "lose", False

    total_win, total_tie, total_lose, total_invalid = 0, 0, 0, 0

    with BatchInferenceProxy(mcts.network, max_batch_size=workers) as proxy:
        proxy_mcts = copy.copy(mcts)
        proxy_mcts.network = proxy

        def _worker_task(game_idx: int) -> Tuple[str, bool]:
            with proxy.worker():
                return _play_single_game(
                    game_idx=game_idx,
                    worker_env=copy.deepcopy(env),
                    worker_mcts=proxy_mcts,
                )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_worker_task, range(step_num)))

    for outcome, is_invalid in results:
        if is_invalid:
            total_invalid += 1
        if outcome == "win":
            total_win += 1
        elif outcome == "tie":
            total_tie += 1
        else:
            total_lose += 1

    return {
        "win": total_win,
        "lose": total_lose,
        "invalid": total_invalid,
        "tie": total_tie,
        "win_percentage": total_win / max(1, step_num),
    }