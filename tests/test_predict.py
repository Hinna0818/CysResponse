import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/sites.tsv"


class PredictionTest(unittest.TestCase):
    def setUp(self):
        (ROOT / "work").mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=ROOT / "work")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_cli(self, sites, output, *args):
        return subprocess.run(
            [sys.executable, "predict.py", "--sites", sites, "--output", output, *args],
            cwd=ROOT, text=True, capture_output=True,
        )

    def test_example(self):
        # 首次运行会按示例蛋白编号下载参考数据，后续测试复用本地缓存。
        full = self.folder / "all.tsv"
        single = self.folder / "ida.tsv"
        for dest, args in [(full, []), (single, ["--metabolite", "IDA"])]:
            call = self.run_cli(EXAMPLE, dest, *args)
            self.assertEqual(call.returncode, 0, call.stderr)
        table = pd.read_table(full)
        ids = pd.read_table(EXAMPLE).site_id.tolist()
        self.assertEqual(set(table.metabolite), {"IDA", "I3S", "5HTP", "CAA", "CDCA", "DCA", "FA"})
        for _, rows in table.groupby("metabolite"):
            self.assertEqual(rows.site_id.tolist(), ids)
        self.assertTrue(np.isfinite(table.score_Consensus2_ens5).all())
        self.assertTrue(table.prob_Consensus2_ens5.between(0, 1).all())
        ida = table[table.metabolite == "IDA"].reset_index(drop=True)
        pd.testing.assert_frame_equal(ida, pd.read_table(single), check_exact=True)
        before = full.read_bytes()
        self.assertNotEqual(self.run_cli(EXAMPLE, full).returncode, 0)
        self.assertEqual(full.read_bytes(), before)

    def test_invalid_sites(self):
        sites = self.folder / "sites.tsv"
        output = self.folder / "predictions.tsv"
        for values, message in [(["P09382_C43"] * 2, "重复"), (["P09382_C1"], "实际为 M"),
                                (["P09382_C136"], "超出蛋白长度")]:
            with self.subTest(values=values):
                pd.DataFrame({"site_id": values}).to_csv(sites, sep="\t", index=False)
                call = self.run_cli(sites, output)
                self.assertNotEqual(call.returncode, 0)
                self.assertIn(message, call.stderr)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
