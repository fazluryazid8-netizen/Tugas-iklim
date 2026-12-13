"""

test_kmeans.py
Pengujian unit untuk modul python/kmeans_lampung.py:
- Kasus normal (dataset iklim Provinsi Lampung, k=3, k=4, filter tahunan)
- Kondisi batas / edge case (k=1, k > n, varians nol/fitur identik, normalisasi nama wilayah, input kosong)
"""

import unittest
from pathlib import Path

from kmeans_lampung import (
    cluster_csv_payload,
    normalize_region_name,
    run_kmeans,
    scale_features,
)


class TestKMeansLampung(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent.parent
        cls.csv_text = (root / "data" / "lampung_climate.csv").read_text(encoding="utf-8")

    def test_normal_lampung_15_regions_k3(self):
        """Kasus normal: seluruh 15 Kabupaten/Kota terpetakan ke 3 klaster dan konvergen."""
        res = cluster_csv_payload(self.csv_text, k=3, period_filter="all")
        self.assertEqual(res["engine"], "python")
        self.assertEqual(len(res["items"]), 15)
        self.assertTrue(res["converged"])
        self.assertGreater(res["inertia"], 0.0)
        self.assertEqual(len(res["elbowPoints"]), 6)

    def test_normal_yearly_comparison(self):
        """Kasus normal: perbandingan klaster tahun 2024 vs 2025 tersedia untuk 15 wilayah."""
        res = cluster_csv_payload(self.csv_text, k=4, period_filter="year:2025")
        self.assertEqual(res["k"], 4)
        self.assertEqual(len(res["yearComparison"]), 15)

    def test_edge_k_equals_1_and_k_exceeds_n(self):
        """Kondisi batas: k=1 dan k > jumlah observasi ditangani aman tanpa error."""
        sample = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
