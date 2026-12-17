from __future__ import annotations

import subprocess

import pytest

from lenovorgb.config import Config
from lenovorgb.modes import ModeContext, gpu
from lenovorgb.modes.system import load_color


def make_mode(tmp_path, monkeypatch, output="50, 20, 2048, 8192, 65\n", power_dirs=()):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if isinstance(output, Exception):
            raise output
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(gpu, "find_power_dirs", lambda: list(power_dirs))
    monkeypatch.setattr(gpu.subprocess, "run", fake_run)
    config = Config(path=tmp_path / "config.json")
    mode = gpu.GpuMonitor(ModeContext(config=config, stop=None))
    mode.setup()
    return mode, calls


def power_dir(tmp_path, status):
    path = tmp_path / "power"
    path.mkdir()
    (path / "runtime_status").write_text(status)
    (path / "control").write_text("auto")
    return path


def test_parse_reading():
    assert gpu.parse_reading("50, 20, 2048, 8192, 65\n") == [50, 20, 25, 50]
    assert gpu.parse_reading("[N/A], 0, 0, 0, 30") == [0, 0, 0, 0]
    with pytest.raises(ValueError):
        gpu.parse_reading("No devices were found")


def test_each_zone_shows_one_metric(tmp_path, monkeypatch):
    mode, _ = make_mode(tmp_path, monkeypatch)
    assert mode.step(1.0) == [load_color(v) for v in (50, 20, 25, 50)]


def test_suspended_gpu_is_not_woken(tmp_path, monkeypatch):
    mode, calls = make_mode(tmp_path, monkeypatch, power_dirs=[power_dir(tmp_path, "suspended")])
    assert mode.step(1.0) == [load_color(0)] * 4
    assert calls == []


def test_idle_gpu_is_polled_less_often(tmp_path, monkeypatch):
    mode, calls = make_mode(
        tmp_path,
        monkeypatch,
        output="0, 0, 10, 8192, 40\n",
        power_dirs=[power_dir(tmp_path, "active")],
    )
    for _ in range(gpu.IDLE_READINGS + 3):
        mode.step(1.0)
    assert len(calls) == gpu.IDLE_READINGS


def test_repeated_failures_are_reported(tmp_path, monkeypatch):
    mode, _ = make_mode(tmp_path, monkeypatch, output=subprocess.TimeoutExpired("nvidia-smi", 3))
    assert mode.step(1.0) is None
    assert mode.step(1.0) is None
    with pytest.raises(gpu.GpuUnavailable):
        mode.step(1.0)


def test_missing_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: None)
    config = Config(path=tmp_path / "config.json")
    with pytest.raises(gpu.GpuUnavailable):
        gpu.GpuMonitor(ModeContext(config=config, stop=None)).setup()


def test_only_nvidia_display_devices_are_watched(tmp_path):
    for name, vendor, pci_class in (
        ("gpu", "0x10de", "0x030000"),
        ("audio", "0x10de", "0x040300"),
        ("igpu", "0x8086", "0x030000"),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "vendor").write_text(vendor)
        (tmp_path / name / "class").write_text(pci_class)
    assert gpu.find_power_dirs(tmp_path) == [tmp_path / "gpu" / "power"]
