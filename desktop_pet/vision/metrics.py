from __future__ import annotations

from collections import Counter
from math import ceil


class LatencyHistogram:
    """Keep 10 ms buckets up to 60 seconds, plus one overflow bucket."""

    def __init__(self) -> None:
        self._buckets: Counter[int] = Counter()
        self._count = 0
        self._maximum_ms = 0.0

    def add(self, milliseconds: float) -> None:
        self._buckets[min(ceil(milliseconds / 10), 6001)] += 1
        self._count += 1
        self._maximum_ms = max(self._maximum_ms, milliseconds)

    def summary(self) -> dict[str, int | float | None]:
        target = ceil(self._count * 0.95)
        seen = 0
        p95 = None
        for bucket, count in sorted(self._buckets.items()):
            seen += count
            if seen >= target:
                p95 = bucket * 10 if bucket <= 6000 else None
                break
        return {
            "samples": self._count,
            "p95_upper_bound_ms": p95,
            "over_60s": self._buckets[6001],
            "max_ms": round(self._maximum_ms, 1) if self._count else None,
        }


class ResourceSampler:
    def __init__(self, *, gpu: bool, gpu_uuid: str | None) -> None:
        import psutil

        self._process = psutil.Process()
        self._nvml = None
        self._gpu = None
        self._peaks: dict[str, int] = {}
        self._gpu_load_sum = 0
        self._gpu_samples = 0
        if gpu:
            import pynvml

            try:
                pynvml.nvmlInit()
                self._nvml = pynvml
                if pynvml.nvmlDeviceGetCount() == 1:
                    self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
                elif gpu_uuid:
                    self._gpu = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            except pynvml.NVMLError:
                pass

    def sample(self) -> None:
        memory = self._process.memory_info()
        self._peak("process_rss_peak_bytes", memory.rss)
        if hasattr(memory, "private"):
            self._peak("process_private_peak_bytes", memory.private)
        if self._gpu is None or self._nvml is None:
            return
        try:
            memory_used = self._nvml.nvmlDeviceGetMemoryInfo(self._gpu).used
            self._peak("adapter_vram_used_peak_bytes", memory_used)
        except self._nvml.NVMLError:
            pass
        try:
            utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._gpu).gpu
            self._peak("adapter_gpu_load_peak_percent", utilization)
            self._gpu_load_sum += utilization
            self._gpu_samples += 1
        except self._nvml.NVMLError:
            pass

    def _peak(self, key: str, value: int) -> None:
        self._peaks[key] = max(self._peaks.get(key, 0), value)

    def summary(self) -> dict[str, int | float | None]:
        return {
            **self._peaks,
            "adapter_gpu_load_samples": self._gpu_samples,
            "adapter_gpu_load_mean_percent": (
                round(self._gpu_load_sum / self._gpu_samples, 1) if self._gpu_samples else None
            ),
        }

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except self._nvml.NVMLError:
                pass
