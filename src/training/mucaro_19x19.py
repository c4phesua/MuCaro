import os
from functools import partial

os.environ['KERAS_BACKEND'] = 'torch'

from training.network19x19 import get_mucaro_19x19_network
import torch
from environment.caro import Board
from mcts.tree import MCTS
from model.trainer import MuCaroTrainer
from training.utils import set_global_default_device, save_replay_buffer, load_replay_buffer
from environment.fast_eval import caro_evaluator
from model.utils import load_checkpoint

MODEL_NAME = "19x19"
GAMMA = 0.994
CHECK_POINT_DIR = 'checkpoints'
torch.set_default_device('cuda')

if __name__ == '__main__':
    set_global_default_device()
    buffer_path = os.path.join(CHECK_POINT_DIR, "buffers", f"{MODEL_NAME}-buffer.pt")
    checkpoint_path = os.path.join(CHECK_POINT_DIR, f"{MODEL_NAME}-v4-760-0pct.pt")
    mu_network = get_mucaro_19x19_network()
    _, optimization_state, _ = load_checkpoint(checkpoint_path, mu_network)
    env = Board(size=19, win_length=5, is_restricted=True)
    mcts = MCTS(network=mu_network, action_space_size=361)
    mcts.gamma = GAMMA
    mcts.root_dirichlet_alpha = 0.0277
    trainer = MuCaroTrainer(env=env, network=mu_network, mcts=mcts, use_valid_mask=True, valid_mask_radius=3,
                            unroll_steps=5, discount=GAMMA, temp_threshold=24, buffer_size=2000, lr=3e-4,
                            num_simulations=224,
                            batch_size=256)
    # trainer.replay_buffer = load_replay_buffer(buffer_path, maxlen=2000)
    # trainer.optimizer.load_state_dict(optimization_state)
    evaluator_fn = partial(
        caro_evaluator,
        num_workers=10,
        eval_simulations=32,
        max_moves=150,
    )
    trainer.run(evaluator=evaluator_fn, num_iterations=3000, train_steps_per_iter=35, games_per_iter=16,
                min_buffer_size=800, model_name=f'{MODEL_NAME}-v5', checkpoint_path=CHECK_POINT_DIR,
                num_workers=16)
    save_replay_buffer(filepath=buffer_path, replay_buffer=trainer.replay_buffer)
