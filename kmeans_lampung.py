"""
kmeans_lampung.py
Implementasi algoritma K-Means Clustering secara modular menggunakan Python murni
(tanpa library black-box eksternal) untuk pemetaan wilayah Provinsi Lampung.

Komponen utama:
1. Pembacaan & agregasi data CSV per Kabupaten/Kota (load_climate_csv, aggregate_regions)
2. Penskalaan fitur Z-Score / Min-Max & transformasi balik (scale_features, inverse_scale_vector)
3. Perhitungan jarak Euclidean & inisialisasi centroid K-Means++ / Random
4. Iterasi K-Means: assignment, update centroid, kriteria berhenti, & inertia J(k)
5. Evaluasi Silhouette Score & Kurva Elbow (k = 1..max_k)

Analisis Kompleksitas Waktu (Component: assign_clusters & run_kmeans):
- Misalkan n = jumlah wilayah (15 Kab/Kota), k = jumlah klaster, d = jumlah fitur, t = jumlah iterasi.
- Fungsi assign_clusters melakukan n * k kali pemanggilan squared_euclidean_distance (masing-masing d operasi).
  T_assign(n) = c1 * n * k * d + c2 * n  -->  Big-O: O(n * k * d) per iterasi.
- Untuk keseluruhan loop run_kmeans hingga t iterasi:
  T_kmeans(n) = t * (c1 * n * k * d + c3 * k * d)  -->  Big-O: O(t * n * k * d).
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
from pathlib import Path
from typing import Any


LAMPUNG_REGIONS = [
    "Bandar Lampung",
    "Lampung Barat",
    "Lampung Selatan",
    "Lampung Tengah",
    "Lampung Timur",
    "Lampung Utara",
    "Mesuji",
    "Metro",
    "Pesawaran",
    "Pesisir Barat",
    "Pringsewu",
    "Tanggamus",
    "Tulang Bawang",
    "Tulang Bawang Barat",
    "Way Kanan",
]

REGION_ALIASES = {
    "balam": "Bandar Lampung",
    "bandarlampung": "Bandar Lampung",
    "lamsel": "Lampung Selatan",
    "lamteng": "Lampung Tengah",
    "lamtim": "Lampung Timur",
    "lamut": "Lampung Utara",
    "lambar": "Lampung Barat",
    "tuba": "Tulang Bawang",
    "tubaba": "Tulang Bawang Barat",
    "pesibar": "Pesisir Barat",
}

DEFAULT_FEATURES = [
    "Total_Curah_Hujan_mm",
    "Rata_Rata_Curah_Hujan_Harian_mm",
    "Rata_Rata_Kelembapan_Persen",
    "Rata_Rata_Suhu_Celcius",
]


def normalize_region_name(raw_name: str) -> str:
    """Menormalkan nama Kabupaten/Kota agar konsisten dengan batas GeoJSON Lampung."""
    if not raw_name:
        return ""
    cleaned = str(raw_name).strip()
    lower = cleaned.lower()
    for prefix in ("kabupaten ", "kab. ", "kab ", "kota "):
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            lower = cleaned.lower()
            break
    if lower in REGION_ALIASES:
        return REGION_ALIASES[lower]
    for canonical in LAMPUNG_REGIONS:
        if canonical.lower() == lower:
            return canonical
    return cleaned


def parse_csv_text(csv_text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Mengurai teks CSV menjadi daftar header dan baris dict."""
    clean = csv_text.lstrip("\ufeff").strip()
    if not clean:
        raise ValueError("Data CSV kosong.")

    first_line = clean.splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(clean), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("Header CSV tidak ditemukan.")

    headers = [h.strip() for h in reader.fieldnames if h is not None]
    rows: list[dict[str, Any]] = []
    for raw_row in reader:
        row: dict[str, Any] = {}
        for h in headers:
            val_str = (raw_row.get(h) or "").strip()
            try:
                num = float(val_str.replace(",", "."))
                row[h] = num if math.isfinite(num) else val_str
            except ValueError:
                row[h] = val_str
        rows.append(row)

    if not rows:
        raise ValueError("CSV tidak memiliki baris data.")
    return headers, rows


def detect_columns(headers: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mendeteksi kolom wilayah, periode, tahun, dan fitur numerik secara otomatis."""
    region_col = headers[0]
    for h in headers:
        if h.lower() in {
            "kabupaten_kota",
            "kabupaten",
            "kab_kota",
            "kabkot",
            "wilayah",
            "daerah",
            "region",
        }:
            region_col = h
            break

    period_col = next(
        (h for h in headers if h.lower() in {"periode_bulan", "periode", "bulan_tahun"}),
        None,
    )
    year_col = next((h for h in headers if h.lower() in {"tahun", "year"}), None)

    excluded = {
        "latitude",
        "lat",
        "longitude",
        "lon",
        "lng",
        "tahun",
        "year",
        "bulan",
        "month",
        "no",
        "id",
        region_col.lower(),
    }

    numeric_cols: list[str] = []
    for h in headers:
        non_empty = [r[h] for r in rows if r.get(h) not in ("", None)]
        if not non_empty:
            continue
        num_count = sum(1 for v in non_empty if isinstance(v, (int, float)))
        if num_count / len(non_empty) >= 0.8:
            numeric_cols.append(h)

    features = [c for c in numeric_cols if c.lower() not in excluded]
    if not features:
        features = numeric_cols

    return {
        "region_col": region_col,
        "period_col": period_col,
        "year_col": year_col,
        "numeric_cols": numeric_cols,
        "default_features": features,
    }


def aggregate_by_region(
    rows: list[dict[str, Any]],
    region_col: str,
    feature_cols: list[str],
    period_filter: str = "all",
    period_col: str | None = None,
    year_col: str | None = None,
) -> list[dict[str, Any]]:
    """Mengagregasi observasi multi-periode menjadi satu vektor rata-rata per Kabupaten/Kota."""
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not period_filter or period_filter == "all":
            filtered.append(row)
        elif period_filter.startswith("year:") and year_col:
            target_year = int(period_filter.split(":", 1)[1])
            val = row.get(year_col)
            if isinstance(val, (int, float)) and int(val) == target_year:
                filtered.append(row)
        elif period_filter.startswith("period:") and period_col:
            target_period = period_filter.split(":", 1)[1]
            if str(row.get(period_col, "")) == target_period:
                filtered.append(row)
        else:
            filtered.append(row)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in filtered:
        region = normalize_region_name(str(row.get(region_col, "")))
        if not region:
            continue
        grouped.setdefault(region, []).append(row)

    aggregated: list[dict[str, Any]] = []
    for region in sorted(grouped.keys()):
        reg_rows = grouped[region]
        feat_dict: dict[str, float] = {}
        for col in feature_cols:
            vals = [
                float(r[col])
                for r in reg_rows
                if isinstance(r.get(col), (int, float)) and math.isfinite(float(r[col]))
            ]
            feat_dict[col] = sum(vals) / len(vals) if vals else 0.0
        aggregated.append(
            {
                "region": region,
                "rowCount": len(reg_rows),
                "features": feat_dict,
            }
        )
    return aggregated


def squared_euclidean_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Menghitung jarak Euclidean kuadrat antara dua vektor fitur berdimensi d."""
    total = 0.0
    for a, b in zip(vec_a, vec_b):
        diff = a - b
        total += diff * diff
    return total


def euclidean_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Menghitung jarak Euclidean antara dua vektor fitur."""
    return math.sqrt(squared_euclidean_distance(vec_a, vec_b))


def scale_features(
    matrix: list[list[float]], mode: str = "zscore"
) -> tuple[list[list[float]], list[dict[str, float]]]:
    """Menormalkan matriks fitur [n x d] menggunakan Z-Score, Min-Max, atau tanpa penskalaan."""
    if not matrix:
        return [], []
    n = len(matrix)
    d = len(matrix[0])
    stats: list[dict[str, float]] = []

    for j in range(d):
        col_vals = [matrix[i][j] for i in range(n)]
        col_min = min(col_vals)
        col_max = max(col_vals)
        mean = sum(col_vals) / n
        variance = sum((v - mean) ** 2 for v in col_vals) / n
        std = math.sqrt(variance)
        stats.append({"min": col_min, "max": col_max, "mean": mean, "std": std})

    scaled: list[list[float]] = []
    for row in matrix:
        new_row: list[float] = []
        for j, val in enumerate(row):
            st = stats[j]
            if mode == "zscore":
                new_row.append((val - st["mean"]) / st["std"] if st["std"] > 1e-12 else 0.0)
            elif mode == "minmax":
                span = st["max"] - st["min"]
                new_row.append((val - st["min"]) / span if span > 1e-12 else 0.0)
            else:
                new_row.append(val)
        scaled.append(new_row)

    return scaled, stats


def inverse_scale_vector(
    vector: list[float], stats: list[dict[str, float]], mode: str = "zscore"
) -> list[float]:
    """Mengembalikan centroid dari skala ternormalisasi ke satuan data asli."""
    restored: list[float] = []
    for j, val in enumerate(vector):
        st = stats[j]
        if mode == "zscore":
            restored.append(val * st["std"] + st["mean"] if st["std"] > 1e-12 else st["mean"])
        elif mode == "minmax":
            span = st["max"] - st["min"]
            restored.append(val * span + st["min"] if span > 1e-12 else st["min"])
        else:
            restored.append(val)
    return restored


def initialize_centroids(
    data: list[list[float]], k: int, method: str = "kmeans++", rng: random.Random | None = None
) -> list[list[float]]:
    """Menginisialisasi k centroid awal menggunakan metode K-Means++ atau Random."""
    n = len(data)
    if k <= 0 or k > n:
        raise ValueError(f"Jumlah klaster k={k} tidak valid untuk {n} observasi.")

    rand = rng or random.Random(42)

    if method == "random":
        indices = list(range(n))
        rand.shuffle(indices)
        return [list(data[idx]) for idx in indices[:k]]

    # K-Means++: probabilitas pemilihan proporsional dengan kuadrat jarak terdekat
    centroids = [list(data[rand.randrange(n)])]
    for c in range(1, k):
        dist_sq = []
        total_d2 = 0.0
        for point in data:
            min_d2 = min(squared_euclidean_distance(point, cen) for cen in centroids)
            dist_sq.append(min_d2)
            total_d2 += min_d2

        if total_d2 <= 1e-12:
            centroids.append(list(data[c % n]))
            continue

        target = rand.random() * total_d2
        cumulative = 0.0
        chosen_idx = n - 1
        for i, d2 in enumerate(dist_sq):
            cumulative += d2
            if cumulative >= target:
                chosen_idx = i
                break
        centroids.append(list(data[chosen_idx]))
    return centroids


def assign_clusters(
    data: list[list[float]], centroids: list[list[float]]
) -> tuple[list[int], float, list[float]]:
    """Menetapkan setiap data ke centroid terdekat dan menghitung Inertia J(k)."""
    assignments: list[int] = []
    distances: list[float] = []
    inertia = 0.0

    for point in data:
        best_cluster = 0
        best_d2 = math.inf
        for c_idx, centroid in enumerate(centroids):
            d2 = squared_euclidean_distance(point, centroid)
            if d2 < best_d2:
                best_d2 = d2
                best_cluster = c_idx
        assignments.append(best_cluster)
        distances.append(math.sqrt(best_d2))
        inertia += best_d2

    return assignments, inertia, distances


def update_centroids(
    data: list[list[float]], assignments: list[int], k: int, distances: list[float]
) -> list[list[float]]:
    """Menghitung ulang centroid sebagai rata-rata anggota tiap klaster."""
    d = len(data[0])
    sums = [[0.0] * d for _ in range(k)]
    counts = [0] * k

    for point, cluster_idx in zip(data, assignments):
        counts[cluster_idx] += 1
        for j in range(d):
            sums[cluster_idx][j] += point[j]

    new_centroids: list[list[float]] = []
    for c in range(k):
        if counts[c] == 0:
            # Kondisi batas klaster kosong: ambil titik terjauh dari centroidnya
            farthest_idx = max(range(len(data)), key=lambda i: distances[i])
            new_centroids.append(list(data[farthest_idx]))
        else:
            new_centroids.append([s / counts[c] for s in sums[c]])
    return new_centroids


def compute_silhouette_score(
    data: list[list[float]], assignments: list[int], k: int
) -> float:
    """Menghitung rata-rata koefisien Silhouette pada rentang [-1, 1]."""
    n = len(data)
    if k <= 1 or k >= n:
        return 0.0

    total = 0.0
    for i in range(n):
        own_c = assignments[i]
        sums = [0.0] * k
        counts = [0] * k
        for j in range(n):
            if i == j:
                continue
            c = assignments[j]
            sums[c] += euclidean_distance(data[i], data[j])
            counts[c] += 1

        if counts[own_c] == 0:
            continue
        a = sums[own_c] / counts[own_c]

        other_avgs = [
            sums[c] / counts[c] for c in range(k) if c != own_c and counts[c] > 0
        ]
        if not other_avgs:
            continue
        b = min(other_avgs)
        denom = max(a, b)
        total += (b - a) / denom if denom > 0 else 0.0

    return total / n


def _order_clusters_deterministically(
    assignments: list[int],
    centroids_scaled: list[list[float]],
    centroids_original: list[list[float]],
) -> tuple[list[int], list[list[float]], list[list[float]]]:
    """Mengurutkan indeks klaster agar penomoran konsisten antar eksperimen & tahun."""
    k = len(centroids_scaled)
    order = sorted(range(k), key=lambda c: sum(centroids_scaled[c]))
    remap = {old_idx: new_idx for new_idx, old_idx in enumerate(order)}
    return (
        [remap[c] for c in assignments],
        [centroids_scaled[idx] for idx in order],
        [centroids_original[idx] for idx in order],
    )


def run_kmeans(
    raw_matrix: list[list[float]],
    k: int = 3,
    scale_mode: str = "zscore",
    init_method: str = "kmeans++",
    seed: int = 42,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Menjalankan pipeline lengkap algoritma K-Means dari inisialisasi hingga konvergensi."""
    if not raw_matrix:
        raise ValueError("Matriks fitur masukan kosong.")

    n = len(raw_matrix)
    effective_k = max(1, min(k, n))
    rng = random.Random(seed)

    scaled_matrix, stats = scale_features(raw_matrix, scale_mode)
    centroids = initialize_centroids(scaled_matrix, effective_k, init_method, rng)

    assignments = [-1] * n
    inertia = 0.0
    distances = [0.0] * n
    iterations = 0
    converged = False

    for it in range(1, max_iterations + 1):
        iterations = it
        prev_assignments = assignments
        assignments, inertia, distances = assign_clusters(scaled_matrix, centroids)
        next_centroids = update_centroids(scaled_matrix, assignments, effective_k, distances)

        max_shift = max(
            euclidean_distance(centroids[c], next_centroids[c]) for c in range(effective_k)
        )
        centroids = next_centroids

        if max_shift <= tolerance or (it > 1 and assignments == prev_assignments):
            converged = True
            break

    assignments, inertia, distances = assign_clusters(scaled_matrix, centroids)
    centroids_original = [
        inverse_scale_vector(c, stats, scale_mode) for c in centroids
    ]
    assignments, centroids, centroids_original = _order_clusters_deterministically(
        assignments, centroids, centroids_original
    )
    point_distances = [
        euclidean_distance(scaled_matrix[i], centroids[assignments[i]]) for i in range(n)
    ]
    silhouette = compute_silhouette_score(scaled_matrix, assignments, effective_k)

    return {
        "k": effective_k,
        "assignments": assignments,
        "centroidsScaled": centroids,
        "centroidsOriginal": centroids_original,
        "pointDistances": point_distances,
        "inertia": inertia,
        "silhouette": silhouette,
        "iterations": iterations,
        "converged": converged,
    }


def compute_elbow_curve(
    raw_matrix: list[list[float]],
    max_k: int = 6,
    scale_mode: str = "zscore",
    init_method: str = "kmeans++",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Menghitung kurva Elbow (Inertia J(k) dan Silhouette) untuk k = 1..max_k."""
    limit = min(max_k, len(raw_matrix))
    curve = []
    for k_val in range(1, limit + 1):
        res = run_kmeans(
            raw_matrix,
            k=k_val,
            scale_mode=scale_mode,
            init_method=init_method,
            seed=seed,
        )
        curve.append(
            {
                "k": k_val,
                "inertia": res["inertia"],
                "silhouette": res["silhouette"],
                "iterations": res["iterations"],
            }
        )
    return curve


def cluster_csv_payload(
    csv_text: str,
    k: int = 3,
    period_filter: str = "all",
    feature_cols: list[str] | None = None,
    scale_mode: str = "zscore",
    init_method: str = "kmeans++",
    seed: int = 42,
) -> dict[str, Any]:
    """Pipeline end-to-end: menerima teks CSV dan parameter, menghasilkan hasil JSON lengkap."""
    headers, rows = parse_csv_text(csv_text)
    col_info = detect_columns(headers, rows)
    chosen_features = feature_cols if feature_cols else col_info["default_features"]
    chosen_features = [f for f in chosen_features if f in headers]
    if not chosen_features:
        raise ValueError("Tidak ada fitur numerik yang valid dipilih.")

    aggregated = aggregate_by_region(
        rows,
        region_col=col_info["region_col"],
        feature_cols=chosen_features,
        period_filter=period_filter,
        period_col=col_info["period_col"],
        year_col=col_info["year_col"],
    )
    if not aggregated:
        raise ValueError("Tidak ada data wilayah untuk periode tersebut.")

    raw_matrix = [
        [item["features"][f] for f in chosen_features] for item in aggregated
    ]
    km = run_kmeans(
        raw_matrix,
        k=k,
        scale_mode=scale_mode,
        init_method=init_method,
        seed=seed,
    )
    elbow = compute_elbow_curve(
        raw_matrix,
        max_k=min(6, len(aggregated)),
        scale_mode=scale_mode,
        init_method=init_method,
        seed=seed,
    )

    # Hitung perbandingan tahunan 2024 vs 2025 bila tersedia
    year_comparison: dict[str, dict[str, Any]] = {}
    year_col = col_info["year_col"]
    if year_col:
        years = {
            int(r[year_col])
            for r in rows
            if isinstance(r.get(year_col), (int, float))
        }
        if 2024 in years and 2025 in years:
            agg24 = aggregate_by_region(
                rows, col_info["region_col"], chosen_features, "year:2024", col_info["period_col"], year_col
            )
            agg25 = aggregate_by_region(
                rows, col_info["region_col"], chosen_features, "year:2025", col_info["period_col"], year_col
            )
            if len(agg24) >= 2 and len(agg25) >= 2:
                km24 = run_kmeans(
                    [[it["features"][f] for f in chosen_features] for it in agg24],
                    k=km["k"],
                    scale_mode=scale_mode,
                    init_method=init_method,
                    seed=seed,
                )
                km25 = run_kmeans(
                    [[it["features"][f] for f in chosen_features] for it in agg25],
                    k=km["k"],
                    scale_mode=scale_mode,
                    init_method=init_method,
                    seed=seed,
                )
                m24 = {agg24[i]["region"]: km24["assignments"][i] + 1 for i in range(len(agg24))}
                m25 = {agg25[i]["region"]: km25["assignments"][i] + 1 for i in range(len(agg25))}
                for reg, c24 in m24.items():
                    if reg in m25:
                        c25 = m25[reg]
                        year_comparison[reg] = {
                            "c24": c24,
                            "c25": c25,
                            "changed": c24 != c25,
                        }

    items = []
    for idx, item in enumerate(aggregated):
        c_idx = km["assignments"][idx]
        items.append(
            {
                "region": item["region"],
                "rowCount": item["rowCount"],
                "features": item["features"],
                "clusterIndex": c_idx,
                "clusterLabel": f"Klaster {c_idx + 1}",
                "distanceToCentroid": km["pointDistances"][idx],
            }
        )

    return {
        "engine": "python",
        "k": km["k"],
        "features": chosen_features,
        "inertia": km["inertia"],
        "silhouette": km["silhouette"],
        "iterations": km["iterations"],
        "converged": km["converged"],
        "centroidsOriginal": km["centroidsOriginal"],
        "items": items,
        "elbowPoints": elbow,
        "yearComparison": year_comparison,
    }


def main() -> None:
    """Demonstrasi CLI end-to-end dari pembacaan CSV hingga ringkasan klaster Provinsi Lampung."""
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "lampung_climate.csv"
    csv_text = csv_path.read_text(encoding="utf-8")

    result = cluster_csv_payload(csv_text, k=3, period_filter="all")
    print("=== HASIL K-MEANS CLUSTERING PROVINSI LAMPUNG (PYTHON ENGINE) ===")
    print(
        f"k = {result['k']} | Iterasi = {result['iterations']} | "
        f"Inertia J(k) = {result['inertia']:.4f} | Silhouette = {result['silhouette']:.4f}"
    )
    print("-" * 72)
    for item in result["items"]:
        ch = item["features"]["Total_Curah_Hujan_mm"]
        suhu = item["features"]["Rata_Rata_Suhu_Celcius"]
        print(
            f"{item['region']:<22} -> {item['clusterLabel']} "
            f"(Curah Hujan: {ch:6.1f} mm/bln, Suhu: {suhu:5.2f} C, Jarak: {item['distanceToCentroid']:.3f})"
        )

    out_json = root / "data" / "hasil_clustering_python.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 72)
    print(f"Ringkasan JSON tersimpan di: {out_json}")


if __name__ == "__main__":
    main()
