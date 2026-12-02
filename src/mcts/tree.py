import math
from typing import List, Optional

import numpy as np
import torch

from model.network import MuCaroNetwork
from src.mcts.minmax import MinMaxStats
from src.mcts.node import Node


class MCTS:
    def __init__(self, network: MuCaroNetwork, action_space_size: int):
        self.network: MuCaroNetwork = network
        self.gamma: float = 1.0
        self.pb_c_base: float = 19652.0
        self.pb_c_init: float = 1.25
        self.root_dirichlet_alpha: float = 0.03
        self.root_exploration_fraction: float = 0.25
        self.action_space_size = action_space_size

    def simulate(self, current_state, valid_mask: Optional[list]=None, num_simulations=40, is_training: bool = True):
        if num_simulations <= 0:
            raise ValueError("Number of simulation must greater than 0")
        minmax_norm = MinMaxStats(-1, 1)
        current_state = current_state.unsqueeze(0)
        with torch.inference_mode():
            hidden_state, policy, _ = self.network.initial_inference(current_state)
            if valid_mask is not None:
                valid_mask_tensor = ~torch.tensor(valid_mask, dtype=torch.bool)
                policy = policy.masked_fill(valid_mask_tensor.unsqueeze(0), -torch.inf)
            priors = torch.softmax(policy, dim=-1).squeeze(0).numpy(force=True)
            root = Node(action=-1)
            root.children_priors = priors
            root.hidden_state = hidden_state
            root.visit_count = 1
            if valid_mask is not None:
                root.valid_mask = np.array(valid_mask, dtype=bool)
            if is_training:
                self.add_exploration_noise(root)
            for _ in range(num_simulations):
                current_child: Node = self.select_child(parent=root, min_max_stats=minmax_norm)
                visited_history: List[Node] = [root, current_child]
                while current_child.visit_count > 0:
                    current_child = self.select_child(parent=current_child, min_max_stats=minmax_norm)
                    visited_history.append(current_child)
                parent_state = visited_history[-2].hidden_state
                action_tensor = torch.tensor([current_child.action], dtype=torch.long)
                hidden_state, reward, policy, leaf_value = self.network.recurrent_inference(parent_state, action_tensor)
                current_child.hidden_state = hidden_state
                current_child.reward = reward.squeeze(-1)[0].item()
                priors = torch.softmax(policy, dim=-1).squeeze(0).numpy(force=True)
                current_child.children_priors = priors
                update_value = leaf_value.squeeze(-1)[0].item()
                for visited_node in reversed(visited_history):
                    visited_node.visit_count += 1
                    visited_node.value_sum += update_value
                    minmax_norm.update(update_value)
                    update_value = visited_node.reward - self.gamma * update_value
            return self.cal_distribution(root, num_simulations=num_simulations)

    def cal_distribution(self, root: Node, num_simulations):
        distribution = np.zeros(self.action_space_size, dtype=np.float32)
        for child in root.children.values():
            distribution[child.action] = child.visit_count / num_simulations
        return distribution

    def select_child(self, parent: Node, min_max_stats: MinMaxStats):
        scores = self.ucb_scores(parent, min_max_stats)
        max_child_index = int(np.argmax(scores))
        if max_child_index not in parent.children:
            new_child = Node(action=max_child_index)
            parent.children[max_child_index] = new_child
        return parent.children[max_child_index]

    def ucb_scores(self, parent: Node, min_max_stats: MinMaxStats) -> np.ndarray:
        parent_sqrt_visit = math.sqrt(parent.visit_count)
        c = math.log((parent.visit_count + self.pb_c_base + 1) / self.pb_c_base) + self.pb_c_init
        q_values = np.full(self.action_space_size, min_max_stats.normalize(0.0), dtype=np.float32)
        p_values = np.full(self.action_space_size, parent_sqrt_visit, dtype=np.float32)
        for child in parent.children.values():
            q_value = child.reward + self.gamma * -child.value()
            q_value = min_max_stats.normalize(q_value)
            q_values[child.action] = q_value
            p_values[child.action] = parent_sqrt_visit / (1 + child.visit_count)
        priors_value = c * parent.children_priors * p_values
        scores = q_values + priors_value
        if parent.valid_mask is not None:
            scores = np.where(parent.valid_mask, scores, -np.inf)
        return scores

    def add_exploration_noise(self, root: Node):
        if root.valid_mask is not None:
            valid_actions = [a for a, mask in enumerate(root.valid_mask) if mask]
        else:
            valid_actions = list(range(self.action_space_size))
        alpha = (self.root_dirichlet_alpha * self.action_space_size) / float(len(valid_actions))
        rng = np.random.default_rng()
        noise = rng.dirichlet([alpha] * len(valid_actions))
        frac = self.root_exploration_fraction

        for action, n in zip(valid_actions, noise):
            root.children_priors[action] = root.children_priors[action] * (1.0 - frac) + n * frac
