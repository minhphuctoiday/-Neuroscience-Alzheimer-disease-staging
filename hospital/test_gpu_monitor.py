import subprocess
import unittest
from unittest.mock import patch

import gpu_monitor as gpu


class Telemetry(unittest.TestCase):
    def test_multiple_cards_and_missing_sensors(self):
        devices = gpu.parse_devices('GPU A, 0, 64, 4096, 42, 11.88\nbad line\nGPU B, 111, N/A, 2048, nan, [Not Supported]')
        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0], dict(name='GPU A', load=0, used=64, total=4096, temp=42, watts=11.88))
        for field in ('load', 'used', 'temp', 'watts'):
            self.assertIsNone(devices[1][field])

    def test_driver_absent_timeout_or_failed(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired('smi', 2),
                      subprocess.CalledProcessError(1, 'smi')):
            with patch.object(subprocess, 'run', side_effect=error):
                self.assertEqual(gpu.read_devices(), [])

    def test_cache_expires_even_after_failure(self):
        with patch.object(gpu, '_expires', 0), patch.object(gpu, '_latest', []), \
                patch.object(gpu.time, 'monotonic', side_effect=[1, 1, 4, 7, 7]), \
                patch.object(gpu, 'read_devices', side_effect=[[], [{'name': 'GPU'}]]) as read:
            self.assertEqual(gpu.gpu_snapshot(), [])
            self.assertEqual(gpu.gpu_snapshot(), [])
            self.assertEqual(gpu.gpu_snapshot()[0]['name'], 'GPU')
            self.assertEqual(read.call_count, 2)
