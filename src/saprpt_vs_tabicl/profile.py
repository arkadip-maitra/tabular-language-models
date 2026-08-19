from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import time
from typing import Iterator


@dataclass
class ProfileStats:
    load_s: float = 0.0
    fit_s: float = 0.0
    warmup_s: float = 0.0
    latency_s: float = 0.0
    predict_full_s: float = 0.0
    predict_s: float = 0.0
    latency_n: int = 0
    peak_cuda_bytes: int | None = None
    device: str = "cpu"

    def as_dict(self) -> dict:
        peak_gib = None if self.peak_cuda_bytes is None else self.peak_cuda_bytes / (1024**3)
        return {
            "load_s": round(self.load_s, 4),
            "fit_s": round(self.fit_s, 4),
            "warmup_s": round(self.warmup_s, 4),
            "latency_s": round(self.latency_s, 4),
            "predict_full_s": round(self.predict_full_s, 4),
            "predict_s": round(self.predict_s if self.predict_s else self.latency_s, 4),
            "latency_n": self.latency_n,
            "peak_cuda_gib": None if peak_gib is None else round(peak_gib, 3),
            "device": self.device,
        }


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def reset_cuda_peak() -> None:
    if not _cuda_available():
        return
    import torch

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def peak_cuda_bytes() -> int | None:
    if not _cuda_available():
        return None
    import torch

    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


@contextmanager
def timed() -> Iterator[list[float]]:
    box: list[float] = [0.0]
    start = time.perf_counter()
    try:
        yield box
    finally:
        box[0] = time.perf_counter() - start


def current_device() -> str:
    if _cuda_available():
        import torch

        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"
