"""Unit tests for fluxcp.carbonbench. Synthetic data only; no network."""
import hashlib
import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fluxcp import carbonbench as cb

QC = cb.QC_COL


# ------------------------------------------------------------------ helpers
def raw_targets(**over):
    n = 8
    d = {"TIMESTAMP": [20000101, 20000224, 20000225, 20000226, 20000227, 20000228, 20000229, 20000301],
         "GPP_NT_VUT_USTAR50": [1.0, 1.0, 1.0, -9999, 1.0, 1.0, 1.0, 1.0],
         "RECO_NT_VUT_USTAR50": [2.0] * n, "NEE_VUT_USTAR50": [3.0] * n,
         QC: [1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0],
         "site": ["A"] * 7 + ["B"], "lat": [10.12345] * n, "lon": [20.98765] * n, "IGBP": ["ENF"] * n, "network": ["FLX"] * n}
    d.update(over)
    return pd.DataFrame(d)


KOP = {"A": "C", "B": "D"}
KOPS = {"A": "Cfb", "B": "Dfc"}


# ------------------------------------------------------------------ official filter, loaders, K5
def test_official_filter(tmp_path):
    p = tmp_path / "t.parquet"
    raw_targets().to_parquet(p)
    df, c = cb.load_targets_official(p, KOP, KOPS)
    # raw 8 rows; 2000-01-01 is before the cutoff; the -9999 GPP row is dropped; site B has no Koppen? (it has) so kept
    assert c["raw_rows"] == 8 and c["raw_sites"] == 2
    assert c["after_date_rows"] == 7
    assert c["after_load_rows"] == 6 and list(df["date"].min().strftime("%Y-%m-%d").split()) == ["2000-02-24"]
    assert not any(x in df.columns for x in cb.CB_FLUX_COLS)           # flux dropped
    assert QC in df.columns and set(df.columns) == {"date", "site", "network", "lat", "lon", "IGBP", "Koppen", "Koppen_short", QC}
    assert (df["lat"] == 10.123).all() and (df["lon"] == 20.988).all()  # rounded to 3 decimals
    assert c["qc1_after_load_rows"] == 5


def test_official_filter_koppen_missing_and_date_types():
    # a site without a Koppen entry is dropped by the official dropna; str and datetime TIMESTAMP both work
    df, c = cb._targets_official_frame(raw_targets(TIMESTAMP=[str(x) for x in raw_targets().TIMESTAMP]), {"A": "C"}, {"A": "Cfb"})
    assert set(df["site"]) == {"A"}
    t = pd.to_datetime(raw_targets().TIMESTAMP.astype(str), format="%Y%m%d")
    df2, _ = cb._targets_official_frame(raw_targets(TIMESTAMP=t), KOP, KOPS)
    assert len(df2) == 6
    # a NaN QC is dropped too (QC is part of the official kept columns)
    q = raw_targets()
    q.loc[2, QC] = np.nan
    df3, _ = cb._targets_official_frame(q, KOP, KOPS)
    assert len(df3) == 5


def test_prefix_strip_and_duplicates(tmp_path):
    n = 4
    m = pd.DataFrame({"site": ["FLX_US-Ha1", "FLX_US-Ha1", "US-Ha2", "FLX_US-Ha1"],
                      "date": pd.to_datetime(["2001-01-01", "2001-01-01", "2001-01-01", "2001-01-02"])})
    for i, c in enumerate(cb.MODIS_COLS):
        m[c] = np.arange(n) + 10.0 * i
    e = m[["site", "date"]].copy()
    e["date"] = e["date"].dt.strftime("%Y-%m-%d")
    for i, c in enumerate(cb.ERA5_MINIMAL):
        e[c] = np.arange(n) + 100.0 * i
    m.to_parquet(tmp_path / "m.parquet")
    e.to_parquet(tmp_path / "e.parquet")
    mo, er = cb.load_features_official(tmp_path / "m.parquet", tmp_path / "e.parquet")
    assert sorted(mo["site"].unique()) == ["US-Ha1", "US-Ha2"]
    assert len(mo) == 3 and len(er) == 3                                   # duplicate (date, site) dropped
    first = mo[(mo.site == "US-Ha1") & (mo.date == "2001-01-01")]
    assert first["sur_refl_b01"].iloc[0] == 0.0                           # the first occurrence is kept


def test_k5_assert_no_flux_raises_on_planted_column():
    df = pd.DataFrame({"site": ["a"], "temperature_2m": [1.0]})
    cb.assert_no_flux(df)
    for col in cb.CB_FLUX_COLS:
        with pytest.raises(AssertionError):
            cb.assert_no_flux(df.assign(**{col: 1.0}), "planted")
    cb.assert_no_flux(df.assign(**{QC: 1.0}))                              # QC alone is allowed


def test_k5_tower_vectors_refuse_planted_flux():
    j, roles = synth_joined()
    with pytest.raises(AssertionError):
        cb.tower_vectors(j.assign(GPP_NT_VUT_USTAR50=1.0), roles)


# ------------------------------------------------------------------ join, eligibility
def synth_joined(n_cal=6, n_test=3, days=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, role_rows = [], []
    for i in range(n_cal + n_test):
        s = f"C{i}" if i < n_cal else f"T{i}"
        role_rows.append((s, "calibration" if i < n_cal else "test"))
        X = rng.normal(i, 1, (days, len(cb.PREDICTORS)))
        d = pd.DataFrame(X, columns=list(cb.PREDICTORS))
        d.insert(0, "site", s)
        d.insert(1, "date", pd.date_range("2001-01-01", periods=days))
        d[QC] = 1.0
        d["complete"] = True
        rows.append(d)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(role_rows, columns=["site", "role"])


def test_join_completeness():
    t = pd.DataFrame({"date": pd.to_datetime(["2001-01-01", "2001-01-02", "2001-01-03"]), "site": ["A"] * 3, "network": "FLX",
                      "lat": 0.0, "lon": 0.0, "IGBP": "ENF", "Koppen": "C", "Koppen_short": "Cfb", QC: [1.0, 1.0, 0.5]})
    m = pd.DataFrame({"date": t["date"][:2], "site": "A"})
    for c in cb.MODIS_COLS:
        m[c] = 1.0
    e = pd.DataFrame({"date": t["date"][[0, 2]], "site": "A"})
    for c in cb.ERA5_MINIMAL:
        e[c] = 1.0
    j, cnt = cb.join_complete(t, m, e)
    assert len(j) == 3 and j["complete"].tolist() == [True, False, False]   # day 2 lacks ERA5, day 3 lacks MODIS
    assert cnt["complete_rows"] == 1 and cnt["qc1_complete_rows"] == 1
    m.loc[0, "clouds"] = np.nan
    assert not cb.join_complete(t, m, e)[0]["complete"].any()


def test_eligibility_threshold_30():
    rows = []
    for s, n in (("S29", 29), ("S30", 30)):
        rows += [(s, "FLX", 1.0, 2.0, "ENF", "C", True, 1.0)] * n
        rows += [(s, "FLX", 1.0, 2.0, "ENF", "C", True, 0.5)] * 5       # QC 0.5 days do not count toward n_qc1
        rows += [(s, "FLX", 1.0, 2.0, "ENF", "C", False, 1.0)] * 5      # incomplete days do not count
    j = pd.DataFrame(rows, columns=["site", "network", "lat", "lon", "IGBP", "Koppen", "complete", QC])
    ps = cb.per_site_table(j).set_index("site")
    assert ps.loc["S29", "n_qc1"] == 29 and not ps.loc["S29", "eligible"]
    assert ps.loc["S30", "n_qc1"] == 30 and ps.loc["S30", "eligible"]
    assert ps.loc["S30", "n_qc05"] == 35 and ps.loc["S30", "n_complete"] == 35


# ------------------------------------------------------------------ roles
def _ps(rows):
    return pd.DataFrame(rows, columns=["site", "lat", "lon", "eligible"]).assign(
        network="FLX", IGBP="ENF", Koppen="C", n_complete=100, n_qc1=100, n_qc05=100)


def test_assign_roles_distances():
    ft = pd.DataFrame({"site_id": ["F1", "F2", "F3"], "tower_lat": [0.0, 10.0, 40.0], "tower_lon": [0.0, 0.0, 0.0]})
    d1 = 1 / 111.195   # degrees of latitude per km
    ps = _ps([("F1", 0.0, 0.0, True),                    # calibration
              ("F2", 10.0, 0.0, False),                  # FT id but ineligible
              ("TWIN", 0.5 * d1, 0.0, True),             # 0.5 km from F1 -> excluded
              ("NEAR3", 10.0 + 3 * d1, 0.0, True),       # 3 km from F2 (FT, not calibration) -> excluded at radius 5
              ("FAR20", 20.0 * d1 + 0.0, 5.0, True),     # far from everything (5 deg of longitude) -> test
              ("CALN", 3 * d1, 0.0, True),               # 3 km from calibration F1's coordinates (and from FT F1)
              ("OK", 25.0, 0.0, True),                   # test
              ("INEL", 60.0, 0.0, False)])
    r = cb.assign_roles(ps, ft, 5.0).set_index("site")
    assert r.loc["F1", "role"] == "calibration" and r.loc["F2", "role"] == "ineligible"
    assert r.loc["TWIN", "role"] == "excluded" and r.loc["TWIN", "nearest_ft_id"] == "F1" and r.loc["TWIN", "nearest_ft_km"] < 1
    assert r.loc["NEAR3", "role"] == "excluded" and r.loc["NEAR3", "nearest_ft_id"] == "F2"
    assert r.loc["FAR20", "role"] == "test" and r.loc["OK", "role"] == "test"
    assert r.loc["INEL", "role"] == "ineligible"
    # at 1 km the 3-km towers become test towers, at 10 km the FAR20 tower (5 deg away) stays a test tower
    r1 = cb.assign_roles(ps, ft, 1.0).set_index("site")
    assert r1.loc["NEAR3", "role"] == "test" and r1.loc["TWIN", "role"] == "excluded"
    assert cb.assign_roles(ps, ft, 10.0).set_index("site").loc["FAR20", "role"] == "test"


def test_assign_roles_distance_to_calibration_towers_checked():
    # a calibration tower whose CarbonBench coordinates differ from its FLUXtrapolation coordinates (here 30 km apart)
    ft = pd.DataFrame({"site_id": ["F1"], "tower_lat": [0.0], "tower_lon": [0.0]})
    d1 = 1 / 111.195
    ps = _ps([("F1", 30 * d1, 0.0, True),                # calibration, CB coordinates 30 km from the FT ones
              ("NEARCAL", 32 * d1, 0.0, True),           # 2 km from the calibration tower, 32 km from the FT tower
              ("FARCAL", 50 * d1, 0.0, True)])
    r = cb.assign_roles(ps, ft, 5.0).set_index("site")
    assert r.loc["NEARCAL", "role"] == "excluded" and r.loc["NEARCAL", "reason"] == "within_radius_of_calibration"
    assert r.loc["NEARCAL", "nearest_cal_id"] == "F1" and r.loc["NEARCAL", "nearest_cal_km"] == pytest.approx(2, abs=0.05)
    assert r.loc["FARCAL", "role"] == "test"


def test_pairs_within():
    ft = pd.DataFrame({"site_id": ["F1"], "tower_lat": [0.0], "tower_lon": [0.0]})
    d1 = 1 / 111.195
    ps = _ps([("F1", 0.0, 0.0, True), ("P1", 20.0, 20.0, True), ("P2", 20.0 + 2 * d1, 20.0, True), ("Q", 40.0, 40.0, True)])
    r = cb.assign_roles(ps, ft, 5.0)
    p = cb.pairs_within(r, 5.0)
    assert len(p) == 1 and (p.site_a[0], p.site_b[0]) == ("P1", "P2") and p.dist_km[0] == pytest.approx(2, abs=0.05)


def test_k_rule():
    assert cb.k_rule(167) == 20 and cb.k_rule(181) == 22 and cb.k_rule(160) == 19 and cb.k_rule(175) == 21


# ------------------------------------------------------------------ folds
def test_koppen_folds():
    rng = np.random.default_rng(3)
    cal = pd.DataFrame({"site": [f"S{i:03d}" for i in range(181)], "Koppen": rng.choice(list("ABCDE"), 181, p=[.05, .1, .3, .45, .1])})
    f1 = cb.koppen_folds(cal, 10, 0)
    f2 = cb.koppen_folds(cal.sample(frac=1, random_state=1), 10, 0)         # input order does not matter
    assert f1.equals(f2) and set(f1.fold) == set(range(10))
    assert not f1.equals(cb.koppen_folds(cal, 10, 1))
    for cls, g in f1.groupby("Koppen"):
        cnt = g.fold.value_counts()
        assert cnt.max() - cnt.min() <= 1 or len(g) < 10                  # a class is dealt round-robin: sizes differ by <= 1
        if len(g) >= 10:
            assert cnt.size == 10
        else:
            assert g.fold.nunique() == len(g)                             # small classes: every tower in its own fold
    tot = f1.fold.value_counts()
    assert tot.max() - tot.min() <= 1                                     # the carried offset balances the folds overall
    assert cb.koppen_folds(cal, 10, 0).equals(f1)                         # deterministic


# ------------------------------------------------------------------ vectors
def test_tower_vectors_zscore_with_calibration_stats_only():
    j, roles = synth_joined()
    raw, z = cb.tower_vectors(j, roles)
    cal = roles.site[roles.role == "calibration"].tolist()
    assert raw.shape == (9, 18) and not raw.isna().any().any()
    assert np.allclose(z.loc[cal].mean(), 0, atol=1e-9) and np.allclose(z.loc[cal].std(ddof=0), 1, atol=1e-9)
    j2 = j.copy()
    m = j2.site == "T6"
    j2.loc[m, "temperature_2m"] += 50.0
    raw2, z2 = cb.tower_vectors(j2, roles)
    diff_raw = raw2.ne(raw).any(axis=1)
    diff_z = (z2 - z).abs().gt(0).any(axis=1)
    assert diff_raw[diff_raw].index.tolist() == ["T6"] and diff_z[diff_z].index.tolist() == ["T6"]
    # perturbing a calibration tower changes calibration stats, hence every z-vector but the raw vector of that tower only
    j3 = j.copy()
    j3.loc[j3.site == "C0", "clouds"] += 50.0
    raw3, z3 = cb.tower_vectors(j3, roles)
    assert raw3.ne(raw).any(axis=1)[lambda s: s].index.tolist() == ["C0"]
    assert (z3 - z).abs().gt(0).any(axis=1).sum() == 9
    # incomplete days are ignored
    j4 = j.copy()
    j4.loc[(j4.site == "T7") & (j4.index % 2 == 0), "complete"] = False
    j4.loc[(j4.site == "T7") & (j4.complete == False), "clouds"] = 1e9      # noqa: E712
    assert np.allclose(cb.tower_vectors(j4, roles)[0].loc["T7", "clouds"], j4[(j4.site == "T7") & j4.complete]["clouds"].mean())


# ------------------------------------------------------------------ network pieces (mocked urlopen)
class FakeResp:
    def __init__(self, data, headers, status=206, url="http://x"):
        self._d, self.headers, self.status, self._u = data, headers, status, url
        self._bio = io.BytesIO(data)

    def read(self, n=-1):
        return self._bio.read(n)

    def geturl(self):
        return self._u

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def serve_file(blob, log=None):
    def fake(req, timeout=0):
        rng = req.get_header("Range")
        if log is not None:
            log.append(rng)
        if rng is None:
            return FakeResp(blob, {}, 200)
        a, b = rng.removeprefix("bytes=").split("-")
        a, b = int(a), min(int(b), len(blob) - 1)
        return FakeResp(blob[a:b + 1], {"Content-Range": f"bytes {a}-{b}/{len(blob)}"}, 206)
    return fake


def small_era5_parquet(path, n=5000):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"site": rng.choice(["FLX_A", "FLX_B"], n), "date": pd.date_range("2001-01-01", periods=n).strftime("%Y-%m-%d")})
    for c in (*cb.ERA5_MINIMAL, "extra1", "extra2"):
        d[c] = rng.normal(size=n)
    pq.write_table(pa.Table.from_pandas(d, preserve_index=False), path, row_group_size=1200)
    return d


def test_http_range_file_matches_local_read(tmp_path, monkeypatch):
    p = tmp_path / "e.parquet"
    d = small_era5_parquet(p)
    blob = p.read_bytes()
    log = []
    monkeypatch.setattr(cb, "_urlopen", serve_file(blob, log))
    f = cb.HttpRangeFile("http://x/e.parquet", buf_bytes=4096)
    assert f.size == len(blob) and f.seekable() and f.readable()
    cols = ["site", "date", *cb.ERA5_MINIMAL]
    got = pq.ParquetFile(f).read(columns=cols).to_pandas()
    want = pq.read_table(p, columns=cols).to_pandas()
    pd.testing.assert_frame_equal(got, want)
    # plain file protocol
    f.seek(10)
    assert f.read(5) == blob[10:15] and f.tell() == 15
    f.seek(-8, io.SEEK_END)
    assert f.read(100) == blob[-8:] and f.read(5) == b""
    b = bytearray(6)
    f.seek(3)
    assert f.readinto(b) == 6 and bytes(b) == blob[3:9]
    assert all(r.startswith("bytes=") for r in log if r)
    f2 = cb.HttpRangeFile("http://x/e.parquet", size=len(blob), buf_bytes=len(blob))   # one buffer holds the file: one request
    f2.seek(0)
    f2.read(100)
    f2.seek(500)
    f2.read(100)
    assert f2.n_requests == 1
    f3 = cb.HttpRangeFile("http://x/e.parquet", size=len(blob) + 1)
    with pytest.raises(cb.CheckFailed):                                     # Content-Range total disagrees with the pinned size
        f3.read(10)


def _era_kw(blob, d):
    return dict(url="http://x/e.parquet", expected_size=len(blob), expected_sha=hashlib.sha256(blob).hexdigest(),
                expected_rows=len(d), buf_bytes=4096)


def test_read_era5_minimal(tmp_path, monkeypatch):
    p = tmp_path / "e.parquet"
    d = small_era5_parquet(p)
    blob = p.read_bytes()
    kw = _era_kw(blob, d)
    sha = kw["expected_sha"]
    monkeypatch.setattr(cb, "_urlopen", serve_file(blob))
    monkeypatch.setattr(cb, "_linked_headers", lambda url, timeout=60: {"x-linked-etag": f'"{sha}"', "x-linked-size": str(len(blob))})
    out = tmp_path / "out" / "era5_minimal.parquet"
    info = cb.read_era5_minimal(out, **kw)
    got = pq.read_table(out)
    assert got.column_names == ["site", "date", *cb.ERA5_MINIMAL] and got.num_rows == len(d) == info["rows"]
    assert info["row_groups"] == 5
    # wrong etag, wrong size and wrong row count are refused loudly
    monkeypatch.setattr(cb, "_linked_headers", lambda url, timeout=60: {"x-linked-etag": '"deadbeef"', "x-linked-size": str(len(blob))})
    with pytest.raises(cb.CheckFailed, match="etag"):
        cb.read_era5_minimal(tmp_path / "bad.parquet", **kw)
    monkeypatch.setattr(cb, "_linked_headers", lambda url, timeout=60: {"x-linked-etag": f'"{sha}"', "x-linked-size": "1"})
    with pytest.raises(cb.CheckFailed, match="size"):
        cb.read_era5_minimal(tmp_path / "bad.parquet", **kw)
    monkeypatch.setattr(cb, "_linked_headers", lambda url, timeout=60: {"x-linked-etag": f'"{sha}"', "x-linked-size": str(len(blob))})
    with pytest.raises(cb.CheckFailed, match="rows"):
        cb.read_era5_minimal(tmp_path / "bad.parquet", **{**kw, "expected_rows": len(d) + 1})
    assert not (tmp_path / "bad.parquet").exists()


def test_download_verified(tmp_path, monkeypatch):
    blob = b"x" * 5000
    sha = hashlib.sha256(blob).hexdigest()
    monkeypatch.setattr(cb, "_urlopen", serve_file(blob))
    rec = cb.download_verified("f.bin", tmp_path, pins={"f.bin": (sha, 5000)}, json_sizes={}, url="http://x/f.bin", chunk=700)
    assert rec["status"] == "downloaded" and (tmp_path / "f.bin").read_bytes() == blob and not (tmp_path / "f.bin.part").exists()
    rec2 = cb.download_verified("f.bin", tmp_path, pins={"f.bin": (sha, 5000)}, json_sizes={}, url="http://x/f.bin")
    assert rec2["status"] == "verified_existing" and rec2["md5"] == hashlib.md5(blob).hexdigest()
    # JSON: size checked, md5 recorded
    jb = b'{"a": 1}'
    monkeypatch.setattr(cb, "_urlopen", serve_file(jb))
    r = cb.download_verified("k.json", tmp_path, pins={}, json_sizes={"k.json": len(jb)}, url="http://x/k.json")
    assert r["md5"] == hashlib.md5(jb).hexdigest() and not r["sha256_pinned"]
    # a wrong sha256 is refused and leaves nothing behind (retry sleeps are skipped: CheckFailed is not retried)
    with pytest.raises(cb.CheckFailed):
        cb.download_verified("g.bin", tmp_path, pins={"g.bin": ("0" * 64, 5000)}, json_sizes={}, url="http://x/g")
    monkeypatch.setattr(cb, "_urlopen", serve_file(blob))
    assert not (tmp_path / "g.bin").exists() and not (tmp_path / "g.bin.part").exists()


def test_pins():
    assert cb.URL_TEMPLATE.format(REVISION=cb.REVISION, file="x") == \
        "https://huggingface.co/datasets/alexroz/CarbonFluxBench/resolve/a3a84f90410924b258b1273943c0ec0ce14a62a9/x"
    assert len(cb.MODIS_COLS) == 12 and len(cb.ERA5_MINIMAL) == 6 and len(cb.PREDICTORS) == 18
    assert cb.PINS["ERA5.parquet"][1] == 5005044583


# ------------------------------------------------------------------ K3b / K3c
def test_k3b_size_null_in_loose_band():
    rng = np.random.default_rng(5)
    n = 120
    v = rng.normal(0, 1, n) * (rng.random(n) < 0.7)                         # mean-zero-ish, point mass at 0
    codes = np.arange(n) // 2                                             # 60 clusters of 2
    r = cb.k3b_size(v, codes, 100, n_rep=200, n_boot=500, seed=1)
    assert 0.01 <= r["rej_percentile"] <= 0.12 and 0.01 <= r["rej_studentized"] <= 0.12, r
    assert r["n_target"] == 100 and r["mean_resampled_towers"] >= 100


def test_k3b_size_planted_shift_rejects():
    rng = np.random.default_rng(6)
    v = rng.normal(-0.8, 0.5, 120)
    codes = np.arange(120) // 2
    r = cb.k3b_size(v, codes, 100, n_rep=100, n_boot=500, seed=1, recentre=False)
    assert r["rej_percentile"] > 0.8 and r["rej_studentized"] > 0.8
    assert cb.k3_verdict({"a": {"in_band_percentile": True, "in_band_studentized": False}}) == "K3B_PASS"
    assert cb.k3_verdict({"a": {"in_band_percentile": False, "in_band_studentized": True}}) == "K3C_PASS"
    assert cb.k3_verdict({"a": {"in_band_percentile": False, "in_band_studentized": False}}) == "FAIL_RETURN_TO_PI"


# ------------------------------------------------------------------ power
def test_power_table_reproduces_note_at_298():
    t = cb.power_table(298)
    pw = {(r.anchor, r.cell): r.power for r in t.itertuples()}
    want = {"03f_effect": (0.75, 0.69), "03f_without_ES-LJu": (0.44, 0.43), "half_03f_effect": (0.31, 0.28), "03e_held_out": (1.00, 0.36)}
    for a, (s, ta) in want.items():
        assert round(pw[(a, "spatial")], 2) == s and round(pw[(a, "TA40")], 2) == ta, (a, pw)
    mde = t.dropna(subset=["mde80"]).mde80
    assert all(abs(m - 0.0017) <= 0.0001 for m in mde)
    for n, m in ((250, 0.0019), (200, 0.0021)):
        mm = cb.power_table(n).dropna(subset=["mde80"]).mde80
        assert all(abs(x - m) <= 0.0001 for x in mm)
    assert cb.power_table(200).query("anchor == '03f_effect' and cell == 'spatial'").power.iloc[0] == pytest.approx(0.60, abs=0.005)
