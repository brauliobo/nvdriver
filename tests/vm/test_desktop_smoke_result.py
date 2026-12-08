"""Verify the structured result from the desktop guest smoke executable."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/vm"))
from run_desktop_drm_guest import read_smoke_result


class DesktopSmokeResultTests(unittest.TestCase):
    def test_requires_one_object_with_a_boolean_passed_field(self):
        for payload in ('{"passed":"false"}', '{"passed":1}', '{}', '[1]', 'null',
                        'invalid', '{"passed":false}\nNV_RS_DESKTOP_JSON {"passed":true}'):
            with self.subTest(payload=payload):
                errors = []
                read_smoke_result(f"NV_RS_DESKTOP_JSON {payload}\n", errors)
                self.assertTrue(errors)
        errors = []
        self.assertIsNone(read_smoke_result("no result\n", errors))
        self.assertTrue(errors)

    def test_preserves_a_well_formed_result(self):
        for passed in ("true", "false"):
            with self.subTest(passed=passed):
                errors = []
                result = read_smoke_result(f'NV_RS_DESKTOP_JSON {{"passed":{passed},"checks":19}}\n', errors)
                self.assertEqual(errors, [])
                self.assertIs(result["passed"], passed == "true")
                self.assertEqual(result["checks"], 19)


if __name__ == "__main__":
    unittest.main()
