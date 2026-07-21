from __future__ import annotations

import subprocess
from dataclasses import dataclass


@dataclass(slots=True)
class HardwareProfile:
    gpu_name: str = "Không phát hiện NVIDIA GPU"
    vram_mb: int = 0
    asr_model: str = "Qwen/Qwen3-ASR-0.6B"
    llm_model: str = "qwen3.5:4b"
    label: str = "CPU/VRAM thấp"


def detect_hardware() -> HardwareProfile:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.splitlines()[0]
        name, memory = [item.strip() for item in output.rsplit(",", 1)]
        vram = int(memory)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return HardwareProfile()

    if vram >= 10_000:
        return HardwareProfile(name, vram, "Qwen/Qwen3-ASR-1.7B", "qwen3.5:9b", "Chất lượng cao 10–12 GB")
    if vram >= 5_500:
        return HardwareProfile(name, vram, "Qwen/Qwen3-ASR-1.7B", "qwen3.5:4b", "Cân bằng 6–8 GB")
    return HardwareProfile(name, vram, "Qwen/Qwen3-ASR-0.6B", "qwen3.5:4b", "Tối ưu RTX 4 GB")
