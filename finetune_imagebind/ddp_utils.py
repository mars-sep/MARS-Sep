from copy import deepcopy
import datetime
import os
import gc
import numpy as np
from pathlib import Path
import torch
import torchvision.transforms.functional as TF
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup_ddp():
    """Init DDP using torchrun exported env vars."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        # Fallback to single-process single-GPU
        rank, world_size, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://", timeout=datetime.timedelta(seconds=18000))
    return rank, world_size, local_rank

def unwrap_ddp(m):
    return m.module if isinstance(m, DDP) else m
            
def load_best_checkpoint_all_ranks(model, ckpt_path: str | Path, map_location="cpu", strict=True):
    """Load a checkpoint on every rank (shared filesystem)."""
    ckpt_path = str(ckpt_path)
    if is_main_process():
        assert Path(ckpt_path).exists(), f"Best checkpoint not found: {ckpt_path}"
    if dist.is_initialized():
        dist.barrier()
    state = torch.load(ckpt_path, map_location=map_location)
    unwrap_ddp(model).load_state_dict(state, strict=strict)
    del state
    if dist.is_initialized():
        dist.barrier()

def cleanup_ddp():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

def is_main_process():
    return (not dist.is_initialized()) or dist.get_rank() == 0

def report_cuda_memory(tag: str, device: torch.device):
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize(device)
    alloc = torch.cuda.memory_allocated(device) / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)
    print(f"[{tag}] CUDA mem allocated={alloc:.2f} MB, reserved={reserved:.2f} MB")

def release_cuda_cache(tag: str, device: torch.device):
    # 删除 Python 引用并清空缓存
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        report_cuda_memory(tag, device)

class BestSaver:
    def __init__(self, save_dir: str, filename_best: str = "best_model.pt", keep_in_memory: bool = False):
        self.best_metric = float("inf")
        self.save_path = Path(save_dir) / filename_best
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.keep_in_memory = keep_in_memory
        self._best_state = None  # 可选缓存

    @property
    def best_path(self) -> Path:
        return self.save_path

    def update(self, model, metric_value: float, tag: str = ""):
        if metric_value < self.best_metric:
            self.best_metric = metric_value
            state = unwrap_ddp(model).state_dict()
            if is_main_process():
                torch.save(state, self.save_path)
                print(f"[BestSaver] {tag} improved: {metric_value:.6f} -> {self.save_path}")
            if self.keep_in_memory:
                from copy import deepcopy
                self._best_state = deepcopy(state)
            del state

    def save_final(self, filename: str = "final_best.pt"):
        if not self.keep_in_memory:
            if is_main_process():
                final_path = self.save_path.parent / filename
                import shutil
                shutil.copyfile(self.save_path, final_path)
                print(f"[BestSaver] Final best copied to {final_path}")
            return
        if self._best_state is not None and is_main_process():
            final_path = self.save_path.parent / filename
            torch.save(self._best_state, final_path)
            print(f"[BestSaver] Final best re-saved to {final_path}")
