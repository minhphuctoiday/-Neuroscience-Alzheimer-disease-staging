"""Optional host-wide NVIDIA telemetry for the local admin dashboard."""
import csv
import math
import os
from pathlib import Path
import subprocess
import threading
import time

_lock = threading.Lock()
_latest = []
_expires = 0.


def _number(text, maximum=None):
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        return None
    return value


def parse_devices(output):
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 6 or not row[0].strip():
            continue
        name, load, used, total, temp, watts = row
        devices.append(dict(name=name.strip(), load=_number(load, 100),
                            used=_number(used), total=_number(total),
                            temp=_number(temp), watts=_number(watts)))
    return devices


def read_devices():
    # Only run the system driver utility, never an executable from the project.
    exe = (Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvidia-smi.exe'
           if os.name == 'nt' else Path('/usr/bin/nvidia-smi'))
    try:
        result = subprocess.run([
            str(exe),
            '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
            '--format=csv,noheader,nounits',
        ], capture_output=True, check=True, timeout=2, encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_devices(result.stdout)


def gpu_snapshot():
    global _latest, _expires
    with _lock:
        if time.monotonic() >= _expires:
            _latest = read_devices()
            _expires = time.monotonic() + 5
        return _latest
