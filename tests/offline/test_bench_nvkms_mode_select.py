import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('bench',Path(__file__).resolve().parents[2]/'tools/bench_nvkms_mode_select.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class ReviewRegressionTests(unittest.TestCase):
 def test_oracle(self):
  good=b'x\n'*32768;mod.validate_oracle({'baseline':good,'candidate':good})
  for a,b in [(good,good+b'wrong'),(b'',b'')]:
   with self.assertRaises(ValueError):mod.validate_oracle({'baseline':a,'candidate':b})
