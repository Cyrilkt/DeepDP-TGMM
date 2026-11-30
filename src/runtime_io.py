"""Portable runtime paths; no changes to clustering computations."""
import os
from pathlib import Path
import inspect
import torch


def trusted_load(path):
    """Load a trusted local tensor/NumPy/checkpoint file on the CPU.

    Legacy files may use pickle; never use this on untrusted files.
    """
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def output_path(relative):
    path = Path(os.environ.get("DEEPDP_OUTPUT_DIR", "outputs")) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def debug_save(value, relative, *, enabled=False):
    root = os.environ.get("DEEPDP_DEBUG_DIR")
    if root is None and not enabled:
        return
    path = Path(root) / relative if root else Path(output_path(Path("debug") / relative))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)


def trainer_gpu_ids(index):
    """The historical --gpus argument is a single visible GPU index, not a count."""
    if index is None:
        return None
    idx = int(index)
    if idx < 0 or idx >= torch.cuda.device_count():
        raise ValueError(f"GPU index {idx} unavailable; omit --gpus for CPU or use --gpus 0 for one visible GPU.")
    torch.cuda.set_device(idx)
    return [idx]
