"""NVIDIA GPU monitoring mode, read through ``nvidia-smi``."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from .base import Frame, Mode
from .system import load_color

QUERY = "utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu"
TEMP_COLD_C = 40.0
TEMP_HOT_C = 90.0
IDLE_READINGS = 5
IDLE_POLL_SECONDS = 15.0
MAX_FAILURES = 3
PCI_DEVICES = Path("/sys/bus/pci/devices")


class GpuUnavailable(RuntimeError):
    """No NVIDIA GPU can be queried on this system."""


def find_nvidia_smi() -> Optional[str]:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        fallback = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
        if fallback.is_file():
            return str(fallback)
    return None


def find_power_dirs(root: Path = PCI_DEVICES) -> List[Path]:
    """Linux runtime power management folders of the NVIDIA display devices."""
    found = []
    for device in root.glob("*"):
        try:
            vendor = (device / "vendor").read_text().strip()
            pci_class = (device / "class").read_text().strip()
        except OSError:
            continue
        if vendor == "0x10de" and pci_class.startswith("0x03"):
            found.append(device / "power")
    return found


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def parse_reading(output: str) -> List[float]:
    """Turn one CSV line into four percentages: load, memory bus, VRAM, heat."""
    fields = output.strip().splitlines()[0].split(",")
    if len(fields) != 5:
        raise ValueError(f"unexpected nvidia-smi output: {output!r}")
    values = []
    for field in fields:
        try:
            values.append(float(field))
        except ValueError:  # "[N/A]" or "[Not Supported]"
            values.append(0.0)
    load, bus, used, total, temperature = values
    vram = 100.0 * used / total if total > 0 else 0.0
    heat = 100.0 * (temperature - TEMP_COLD_C) / (TEMP_HOT_C - TEMP_COLD_C)
    return [load, bus, vram, max(0.0, min(100.0, heat))]


class GpuMonitor(Mode):
    id = "gpu"
    name = "GPU Monitor"
    description = "Zones show GPU load, memory activity, VRAM and temperature."
    category = "system"
    abbr = "GP"
    accent = "#76b900"
    interval = 1.0

    def setup(self) -> None:
        self._smi = find_nvidia_smi()
        if self._smi is None:
            raise GpuUnavailable(
                "GPU Monitor needs an NVIDIA GPU and driver (nvidia-smi was not found)."
            )
        self._power_dirs = find_power_dirs()
        self._failures = 0
        self._idle = 0
        self._next_query = 0.0

    def _asleep(self) -> bool:
        return bool(self._power_dirs) and all(
            _read(path / "runtime_status") == "suspended" for path in self._power_dirs
        )

    def _can_sleep(self) -> bool:
        return any(_read(path / "control") == "auto" for path in self._power_dirs)

    def _query(self) -> List[float]:
        result = subprocess.run(
            [self._smi, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
            # Stops a console window flashing up from the windowed Windows build.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return parse_reading(result.stdout)

    def step(self, dt: float) -> Optional[Frame]:
        # Querying a suspended laptop GPU would wake it and drain the battery.
        if self._asleep():
            self._idle = 0
            self._next_query = 0.0
            return self.fill(load_color(0))
        if time.monotonic() < self._next_query:
            return None
        try:
            values = self._query()
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                raise GpuUnavailable(f"Could not read the NVIDIA GPU: {exc}") from exc
            return None
        self._failures = 0
        self._idle = self._idle + 1 if values[0] == 0 else 0
        # Frequent queries keep the GPU awake, so ease off once it is idle.
        if self._idle >= IDLE_READINGS and self._can_sleep():
            self._next_query = time.monotonic() + IDLE_POLL_SECONDS
        return [load_color(value) for value in values]
