import threading

import torch


def set_global_default_device(device: str = "cuda"):
    torch.set_default_device(device)
    orig_run = threading.Thread.run

    def _run_with_device(self, *args, **kwargs):
        torch.set_default_device(device)
        return orig_run(self, *args, **kwargs)

    threading.Thread.run = _run_with_device
