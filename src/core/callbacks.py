"""
统一的Callback组件

包含：
- StepProfiler: 详细的step级别profiling（支持文件输出和控制台输出）
"""

import json
import time
from datetime import datetime
from pathlib import Path

import torch
import pytorch_lightning as pl


class StepProfiler(pl.Callback):
    """
    逐步 profiling（含数据等待/前向/反向/优化）

    Args:
        enabled: 是否启用
        mode: 'file' (输出到文件) 或 'console' (控制台输出)
        warmup_steps: 预热步数
        max_steps: 最大记录步数
        log_every: 每隔多少步输出一次
        out_dir: 输出目录 (mode='file'时使用)
        sync_cuda: 是否同步CUDA
    """

    def __init__(
        self,
        enabled: bool,
        mode: str = 'file',
        warmup_steps: int = 5,
        max_steps: int = 50,
        log_every: int = 10,
        out_dir: str = "../logs/profile",
        sync_cuda: bool = True,
    ):
        self.enabled = enabled
        self.mode = mode
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.log_every = log_every
        self.out_dir = Path(out_dir)
        self.sync_cuda = sync_cuda

        self._fh = None
        self._last_batch_end = None
        self._batch_start = None
        self._forward_end = None
        self._backward_end = None
        self._opt_start = None
        self._opt_end = None
        self._seen = 0
        self._profiled = 0
        self._start_time = None
        self._data_time = None

    def _sync(self):
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer, pl_module):
        if not self.enabled:
            return

        if self.mode == 'file' and trainer.is_global_zero:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = (
                self.out_dir
                / f"profile_rank0_{datetime.now().strftime('%m%d_%H%M%S')}.jsonl"
            )
            self._fh = open(path, "w", encoding="utf-8")

        self._last_batch_end = time.perf_counter()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.enabled:
            return
        self._sync()
        now = time.perf_counter()
        self._data_time = now - self._last_batch_end if self._last_batch_end else None
        self._batch_start = now

    def on_before_backward(self, trainer, pl_module, loss):
        if not self.enabled:
            return
        self._sync()
        self._forward_end = time.perf_counter()

    def on_after_backward(self, trainer, pl_module):
        if not self.enabled:
            return
        self._sync()
        self._backward_end = time.perf_counter()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.enabled:
            return
        self._sync()
        self._opt_start = time.perf_counter()

    def on_after_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.enabled:
            return
        self._sync()
        self._opt_end = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled:
            return
        self._sync()
        end = time.perf_counter()
        self._seen += 1

        in_warmup = self._seen <= self.warmup_steps
        if (not in_warmup) and (self._profiled < self.max_steps):
            batch_time = end - self._batch_start if self._batch_start else None
            fwd_time = (
                (self._forward_end - self._batch_start)
                if (self._forward_end and self._batch_start)
                else None
            )
            bwd_time = (
                (self._backward_end - self._forward_end)
                if (self._backward_end and self._forward_end)
                else None
            )
            opt_time = (
                (self._opt_end - self._opt_start)
                if (self._opt_end and self._opt_start)
                else None
            )
            did_opt = opt_time is not None

            mem_alloc = (
                torch.cuda.memory_allocated() / (1024**2)
                if torch.cuda.is_available()
                else None
            )
            mem_reserved = (
                torch.cuda.memory_reserved() / (1024**2)
                if torch.cuda.is_available()
                else None
            )

            aug_time = None
            if trainer.datamodule is not None:
                aug_time = getattr(trainer.datamodule, "_last_aug_time", None)
            data_loading = None
            if self._data_time is not None:
                if aug_time is None:
                    data_loading = self._data_time
                else:
                    data_loading = max(0.0, self._data_time - aug_time)

            # 输出模式
            if self.mode == 'console':
                # 控制台输出（简化版）
                if trainer.is_global_zero and self.log_every > 0:
                    if self._profiled % self.log_every == 0:
                        data_time_str = f"{self._data_time:.3f}" if self._data_time else "N/A"
                        batch_time_str = f"{batch_time:.3f}" if batch_time else "N/A"
                        print(
                            f"[profile] step={batch_idx} data={data_time_str}s batch={batch_time_str}s"
                        )
            else:
                # 文件输出（详细版）- 只在 rank0
                if trainer.is_global_zero:
                    record = {
                        "epoch": trainer.current_epoch,
                        "batch_idx": batch_idx,
                        "global_step": trainer.global_step,
                        "data_time_s": self._data_time,
                        "data_loading_s": data_loading,
                        "aug_time_s": aug_time,
                        "fwd_time_s": fwd_time,
                        "bwd_time_s": bwd_time,
                        "opt_time_s": opt_time,
                        "batch_time_s": batch_time,
                        "optimizer_step": did_opt,
                        "mem_alloc_mb": mem_alloc,
                        "mem_reserved_mb": mem_reserved,
                    }
                    if self._fh:
                        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        self._fh.flush()

            self._profiled += 1
            if self.log_every > 0 and self._profiled % self.log_every == 0:
                if self._start_time:
                    avg = self._profiled / max(1e-6, (end - self._start_time))
                    if trainer.is_global_zero:
                        print(
                            f"[profile] steps={self._profiled}/{self.max_steps}, avg_steps_per_s={avg:.2f}"
                        )

        if self._seen == self.warmup_steps:
            self._start_time = end

        self._last_batch_end = end
        self._forward_end = None
        self._backward_end = None
        self._opt_start = None
        self._opt_end = None

    def on_fit_end(self, trainer, pl_module):
        if self._fh:
            self._fh.close()
            self._fh = None
