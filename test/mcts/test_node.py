import numpy as np
import pytest
import torch

from src.mcts.node import Node


def test_node_default_initialization():
    """Verify all default attributes on Node creation."""
    node = Node(action=4)

    assert node.action == 4
    assert node.visit_count == 0
    assert node.value_sum == 0.0
    assert node.reward == 0.0
    assert node.hidden_state is None
    assert node.children == {}
    assert node.children_priors is None
    assert node.valid_mask is None


def test_node_stores_priors_and_valid_mask():
    """Verify children_priors and valid_mask NumPy arrays can be assigned cleanly."""
    node = Node(action=-1)
    priors = np.array([0.1, 0.4, 0.5], dtype=np.float32)
    mask = np.array([True, False, True], dtype=bool)

    node.children_priors = priors
    node.valid_mask = mask

    assert node.children_priors is priors
    assert node.valid_mask is mask


def test_node_value_when_unvisited():
    """Unvisited node must return 0.0 without raising ZeroDivisionError."""
    node = Node(action=0)
    assert node.value() == 0.0

    # Even if value_sum is non-zero while visit_count is 0
    node.value_sum = 5.0
    assert node.value() == 0.0


@pytest.mark.parametrize(
    "visit_count, value_sum, expected",
    [
        (1, 1.0, 1.0),
        (4, 2.0, 0.5),
        (3, -1.5, -0.5),
        (5, 0.0, 0.0),
    ],
)
def test_node_value_calculation(visit_count, value_sum, expected):
    """Verify mean value calculation across positive, negative, and zero sums."""
    node = Node(action=0)
    node.visit_count = visit_count
    node.value_sum = value_sum

    assert node.value() == pytest.approx(expected)


def test_node_children_linking_and_independence():
    """Attaching a child must only update that node's dict and not leak to other nodes."""
    parent = Node(action=-1)
    other_node = Node(action=-1)
    child = Node(action=3)

    parent.children[3] = child

    assert parent.children[3] is child
    assert len(parent.children) == 1
    assert 3 not in other_node.children
    assert other_node.children == {}


def test_node_stores_hidden_state_and_reward():
    """Verify hidden_state tensor and scalar reward can be assigned cleanly."""
    node = Node(action=1)
    latent = torch.randn(1, 64, 3, 3)

    node.hidden_state = latent
    node.reward = 1.0

    assert node.hidden_state is latent
    assert node.reward == 1.0


def test_node_uses_slots():
    """Ensure __slots__ prevents dynamic attribute creation and saves memory."""
    node = Node(action=0)

    assert not hasattr(node, "__dict__")
    with pytest.raises(AttributeError):
        node.unexpected_attr = 123