import unittest
from types import SimpleNamespace

from lake_workbench.devices import inspect_devices, resolve_device


def fake_torch(cuda=False, mps=False, cuda_build=True):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda _: "Test GPU"),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        version=SimpleNamespace(cuda="12.9" if cuda_build else None),
        device=lambda name: name,
    )


class DeviceTests(unittest.TestCase):
    def test_auto_priority(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(cuda=cuda, mps=mps):
                torch = fake_torch(cuda, mps)
                self.assertEqual(resolve_device("auto", torch), expected)
                self.assertEqual(inspect_devices(torch)["automatic"], expected)

    def test_explicit_cpu_overrides_available_gpu(self):
        self.assertEqual(resolve_device("cpu", fake_torch(True, True)), "cpu")

    def test_unavailable_gpu_is_not_silently_replaced(self):
        for choice in ("cuda", "mps", "invalid"):
            with self.subTest(choice=choice), self.assertRaises(SystemExit):
                resolve_device(choice, fake_torch())

    def test_device_report_names_and_reasons(self):
        report = inspect_devices(fake_torch(True))
        self.assertIn("Test GPU", report["devices"][0]["name"])
        self.assertFalse(report["devices"][1]["available"])
        self.assertTrue(report["devices"][2]["available"])
        self.assertIn("未包含 CUDA", inspect_devices(fake_torch(cuda_build=False))["devices"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
