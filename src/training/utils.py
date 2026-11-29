import threading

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
