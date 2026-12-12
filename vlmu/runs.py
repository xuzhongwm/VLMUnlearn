"""Run and result directories, and the GPU-memory helper, shared by the scripts."""
import gc
from pathlib import Path

import torch

from .config import localize
from .utils import is_done


# ---------------------------------------------------------------------------------------- paths
def model_dir(cfg):
    return Path(cfg["paths"]["runs"]) / cfg["model"]["name"]


def results_dir(cfg):
    return Path(cfg["paths"]["results"]) / cfg["model"]["name"]


def processed_dir(cfg, log):
    p = Path(cfg["paths"]["processed"])
    if not is_done(p):
        raise RuntimeError(f"processed data missing at {p}: run scripts/prepare_data.py"
                           + (" --debug" if cfg["debug"] else "") + " first")
    return Path(localize(p, log))


def free():
    """Release GPU memory after the caller has dropped its model reference."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
