import os
import threading
from collections import deque
from typing import Optional

import numpy as np
import torch


def set_global_default_device(device: str = "cuda"):
    dev = torch.device(device)

    def _bind_device():
        if dev.type == "cuda" and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else 0
            torch.cuda.set_device(idx)
            torch.empty(1, device=dev)
        torch.set_default_device(dev)

    _bind_device()

    if not getattr(threading.Thread.run, "_device_patched", False):
        orig_run = threading.Thread.run

        def _run_with_device(self, *args, **kwargs):
            _bind_device()
            return orig_run(self, *args, **kwargs)

        _run_with_device._device_patched = True
        threading.Thread.run = _run_with_device


def save_replay_buffer(filepath: str, replay_buffer: deque) -> None:
    """Saves replay_buffer to disk in a compact tensor format (atomic write)."""
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    packed_games = []
    for game in replay_buffer:
        if not game["observations"]:
            continue
        packed_games.append({
            # Board states are strictly 0/1 -> uint8 cuts disk size by 4x
            "observations": torch.stack(game["observations"]).detach().to(device="cpu", dtype=torch.uint8),
            "actions": torch.tensor(game["actions"], dtype=torch.int16),
            "rewards": torch.tensor(game["rewards"], dtype=torch.float32),
            "policies": torch.tensor(np.asarray(game["policies"], dtype=np.float32), dtype=torch.float32),
            "values": torch.tensor(game["values"], dtype=torch.float32),
        })

    payload = {
        "maxlen": replay_buffer.maxlen,
        "games": packed_games,
    }

    # Write to temp file first so a crash never corrupts the previous buffer
    tmp_path = f"{filepath}.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def load_replay_buffer(filepath: str, maxlen: Optional[int] = None) -> deque:
    """Loads games from a saved replay buffer file and returns a new deque."""
    payload = torch.load(filepath, map_location="cpu", weights_only=True)
    packed_games = payload["games"]
    buffer_size = maxlen if maxlen is not None else payload.get("maxlen")
    replay_buffer: deque = deque(maxlen=buffer_size)

    for packed in packed_games:
        obs_tensor = packed["observations"].to(device=torch.get_default_device(), dtype=torch.float32)
        pol_np = packed["policies"].numpy()
        replay_buffer.append({
            "observations": [obs_tensor[i] for i in range(obs_tensor.shape[0])],
            "actions": packed["actions"].tolist(),
            "rewards": packed["rewards"].tolist(),
            "policies": [pol_np[i] for i in range(pol_np.shape[0])],
            "values": packed["values"].tolist(),
        })

    return replay_buffer
