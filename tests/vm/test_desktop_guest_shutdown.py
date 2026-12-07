"""Verify that late shutdown failures invalidate an otherwise successful desktop smoke."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/vm"))
from run_desktop_drm_guest import validate_desktop_serial


class DesktopGuestShutdownTests(unittest.TestCase):
    def test_shutdown_after_a_successful_smoke(self):
        serial = "\n".join((
            "NV_RS_DESKTOP_VM_START",
            "NV_RS_DESKTOP_MODULES_LOADED",
            'NV_RS_DESKTOP_JSON {"passed":true}',
            "NV_RS_DESKTOP_SMOKE_OK",
            "NV_RS_DESKTOP_CLEAN_UNLOAD",
        ))
        self.assertEqual(validate_desktop_serial(serial + "\nreboot: Power down"), [])
        for failure in ("Kernel panic - not syncing: Attempted to kill init!", "NV_RS_DESKTOP_POWEROFF_FAIL"):
            with self.subTest(failure=failure):
                self.assertTrue(validate_desktop_serial(serial + "\n" + failure))


if __name__ == "__main__":
    unittest.main()
