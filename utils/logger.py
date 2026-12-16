import os
from typing import Dict, Any, Optional
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
import torch


class TensorboardLogger:
    def __init__(self, log_dir: str, flush_every: int = 50, **writer_kwargs):
        self.is_master = (not dist.is_initialized()) or (dist.get_rank() == 0)
        self.flush_every = max(1, int(flush_every))
        self._last_flush_step: Optional[int] = None
        self.writer = None
        if self.is_master:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=log_dir, **writer_kwargs)

    def log_scalars(self, scalar_dict: Dict[str, Any], step: int):
        if not self.is_master or self.writer is None:
            return
        for key, value in scalar_dict.items():
            if torch.is_tensor(value):
                value = value.detach().item()
            self.writer.add_scalar(key, float(value), step)
        if (step % self.flush_every == 0) or (self._last_flush_step is None):
            self.writer.flush()
            self._last_flush_step = step

    def log_image(self, tag: str, image, step: int):
        if not self.is_master or self.writer is None:
            return
        self.writer.add_image(tag, image, step)

    def log_histogram(self, tag: str, values, step: int):
        if not self.is_master or self.writer is None:
            return
        if torch.is_tensor(values):
            values = values.detach().float().cpu()
        self.writer.add_histogram(tag, values, step)

    def flush(self):
        if self.is_master and self.writer is not None:
            self.writer.flush()

    def close(self):
        if self.is_master and self.writer is not None:
            self.writer.flush()
            self.writer.close()
