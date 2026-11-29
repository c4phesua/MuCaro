import os
import threading

os.environ['KERAS_BACKEND'] = 'torch'

from training.network19x19 import get_mucaro_19x19_network
import torch
from environment.caro import Board
from mcts.tree import MCTS
from model.trainer import MuCaroTrainer
from environment.eval import random_evaluator

MODEL_NAME = "19x19"
GAMMA = 0.99
torch.set_default_device('cuda')


def set_global_default_device(device: str = "cuda"):
    torch.set_default_device(device)
    orig_run = threading.Thread.run

    def _run_with_device(self, *args, **kwargs):
        torch.set_default_device(device)
        return orig_run(self, *args, **kwargs)

    threading.Thread.run = _run_with_device


if __name__ == '__main__':
    set_global_default_device()
    mu_network = get_mucaro_19x19_network()
    env = Board(size=19, win_length=5, is_restricted=True)
    mcts = MCTS(network=mu_network, action_space_size=361)
    mcts.gamma = GAMMA
    mcts.root_dirichlet_alpha = 0.0277
    trainer = MuCaroTrainer(env=env, network=mu_network, mcts=mcts, use_valid_mask=True, unroll_steps=10,
                            discount=GAMMA, temp_threshold=5, buffer_size=10000, lr=1e-3, num_simulations=80)
    trainer.run(evaluator=random_evaluator, num_iterations=1000, train_steps_per_iter=2, games_per_iter=5,
                min_buffer_size=10, model_name = f'{MODEL_NAME}-v1', checkpoint_path = '../../checkpoints')
