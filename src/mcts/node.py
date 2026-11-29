from typing import Dict


class Node:
    __slots__ = (
        "action",
        "visit_count",
        "value_sum",
        "reward",
        "hidden_state",
        "children",
        "children_priors",
        "valid_mask"
    )

    def __init__(self, action: int):
        self.action = action
        self.visit_count = 0
        self.value_sum = 0.0
        self.reward = 0.0
        self.hidden_state = None
        self.children: Dict[int, Node] = {}
        self.children_priors = None
        self.valid_mask = None

    def value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
