"""CarbonBench (CarbonFluxBench) data audit for the independent-tower test (, design note).

Reads no flux value into any output: the flux columns are used only long enough to dropna (as the official loader does) and
are dropped right after; assert_no_flux guards every frame that leaves this module.

Official loader replicated: carbonfluxbench/utils/targets.py load_targets (code commit 2e8fea5, qc=True, all three targets) and
carbonfluxbench/utils/features.py load_modis / load_era('minimal').
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ------------------------------------------------------------------ pins and constants
REPO = "alexroz/CarbonFluxBench"
REVISION = "a3a84f90410924b258b1273943c0ec0ce14a62a9"
URL_TEMPLATE = "https://huggingface.co/datasets/alexroz/CarbonFluxBench/resolve/{REVISION}/{file}"

# file -> (sha256, size). The JSONs have no sha256 (LFS metadata absent): only the size is pinned, md5 is recorded.
PINS = {
    "target_fluxes_v2.parquet": ("958db84524f6419ab5911182370aa1029d5d4d58c558a008dc1a1000e178853b", 38875499),
    "MOD09GA.parquet": ("9dcc108ec34851dd007a4397f6670abdc20fef2654d2e1d3fec4912bda7a606d", 474179760),
    "ERA5.parquet": ("c4cbfb052211c1720c34da86c38b2d7329acaa35bd85256b7224c33ae3d75123", 5005044583),
}
JSON_SIZES = {"koppen_sites.json": 8145, "koppen_sites_short.json": 9071, "feature_sets.json": 7073}
ERA5_ROWS = 5232636
ERA5_FILE = "ERA5.parquet"

CB_FLUX_COLS = ("GPP_NT_VUT_USTAR50", "RECO_NT_VUT_USTAR50", "NEE_VUT_USTAR50")
QC_COL = "NEE_VUT_USTAR50_QC"
MODIS_COLS = ("sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04", "sur_refl_b05", "sur_refl_b06", "sur_refl_b07",
              "SensorZenith", "SensorAzimuth", "SolarZenith", "SolarAzimuth", "clouds")
ERA5_MINIMAL = ("temperature_2m", "total_precipitation_sum", "surface_net_solar_radiation_sum", "total_evaporation_sum",
                "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation")
PREDICTORS = MODIS_COLS + ERA5_MINIMAL
DATE_CUTOFF = "2000-02-24"          # start of MODIS observations (official loader)
ELIGIBLE_MIN_QC1 = 30
K3B_BAND = (0.031, 0.069)           # binomial 95% band for 500 replicates at alpha 0.05

# paper (Sec 4.5) and dataset README numbers for K4
PAPER = {"sites": 474, "days": 1170682, "qc1": 490232}
README = {"sites": 573, "days": 1405813}


class CheckFailed(RuntimeError):
    """A registered check (size, sha256, etag, row count, schema) failed."""


# ------------------------------------------------------------------ guards
def assert_no_flux(df, what="frame"):
    """K5: no flux column may be present. The QC column is allowed only where the caller states it (it is not in this set)."""
    cols = list(df.columns) if hasattr(df, "columns") else list(df)
    bad = [c for c in cols if c in CB_FLUX_COLS]
    assert not bad, f"{what} carries flux column(s) {bad}"


def file_md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def file_hashes(path, chunk=1 << 22):
    """(size, md5, sha256) in one pass."""
    m, s, n = hashlib.md5(), hashlib.sha256(), 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            m.update(b)
            s.update(b)
            n += len(b)
    return n, m.hexdigest(), s.hexdigest()


# ------------------------------------------------------------------ network (the only place urllib is used)
def _urlopen(req, timeout=120):
    return urllib.request.urlopen(req, timeout=timeout)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # surface the 302 (it carries x-linked-etag / x-linked-size)
        return None


def _linked_headers(url, timeout=60):
    """Headers of the resolve URL's own response (a 302 on the Hub), lower-cased; redirects are not followed."""
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with opener.open(req, timeout=timeout) as r:
            hdr = r.headers
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308):
            raise
        hdr = e.headers
    return {k.lower(): v for k, v in hdr.items()}


def _retry(fn, tries=3, sleep=2.0, what="request"):
    last = None
    for i in range(tries):
        try:
            return fn()
        except CheckFailed:
            raise
        except Exception as e:  # noqa: BLE001 - network errors of every kind are retried
            last = e
            if i < tries - 1:
                time.sleep(sleep * (i + 1))
    raise CheckFailed(f"{what} failed after {tries} tries: {last!r}")


def file_url(file, revision=REVISION):
    return URL_TEMPLATE.format(REVISION=revision, file=file)


def download_verified(file, dest_dir, pins=None, json_sizes=None, url=None, timeout=120, retries=3, chunk=1 << 20):
    """Stream `file` of the pinned revision to dest_dir/file.part, hash while streaming, check size (+ sha256 for the pinned
    parquet files; the JSONs get their size checked and md5 recorded), rename. Skips when the file exists and verifies.
    Returns a record dict. Raises CheckFailed on any mismatch."""
    pins = PINS if pins is None else pins
    json_sizes = JSON_SIZES if json_sizes is None else json_sizes
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file
    want_sha, want_size = (pins[file] if file in pins else (None, json_sizes[file]))

    def _verify(path):
        size, md5, sha = file_hashes(path)
        if size != want_size:
            raise CheckFailed(f"{file}: size {size} != pinned {want_size}")
        if want_sha is not None and sha != want_sha:
            raise CheckFailed(f"{file}: sha256 {sha} != pinned {want_sha}")
        return {"file": file, "path": str(dest), "size": size, "md5": md5, "sha256": sha,
                "sha256_pinned": want_sha is not None}

    if dest.exists():
        try:
            rec = _verify(dest)
            rec["status"] = "verified_existing"
            return rec
        except CheckFailed:
            dest.unlink()  # a corrupt or partial earlier copy: download again

    u = url or file_url(file)
    part = dest.with_name(dest.name + ".part")

    def _stream():
        with _urlopen(urllib.request.Request(u), timeout) as r, open(part, "wb") as out:
            for b in iter(lambda: r.read(chunk), b""):
                out.write(b)

    _retry(_stream, tries=retries, what=f"download {file}")
    try:
        rec = _verify(part)
    except CheckFailed:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    rec["path"] = str(dest)
    rec["status"] = "downloaded"
    return rec


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range GETs, with an 8 MB read-ahead buffer. Large reads are cut into pieces."""

    def __init__(self, url, size=None, buf_bytes=8 << 20, timeout=120, retries=3, max_piece=64 << 20):
        super().__init__()
        self.url, self.buf_bytes, self.timeout, self.retries, self.max_piece = url, buf_bytes, timeout, retries, max_piece
        self._pos, self._buf, self._buf_start = 0, b"", 0
        self._target = None
        self.n_requests = 0
        self.size = size if size is not None else self._probe()

    # -- requests
    def _request(self, start, end):
        target = self._target or self.url
        req = urllib.request.Request(target, headers={"Range": f"bytes={start}-{end}"})
        try:
            with _urlopen(req, self.timeout) as r:
                data = r.read()
                status = getattr(r, "status", None) or r.getcode()
                cr = r.headers.get("Content-Range", "")
                self._target = r.geturl() if hasattr(r, "geturl") else None
        except Exception:
            self._target = None  # a signed redirect target may have expired: resolve again next time
            raise
        self.n_requests += 1
        if status != 206:
            raise CheckFailed(f"server answered {status} to a Range GET (want 206)")
        total = int(cr.rsplit("/", 1)[1]) if "/" in cr else None
        if getattr(self, "size", None) is not None and total is not None and total != self.size:
            raise CheckFailed(f"Content-Range total {total} != expected size {self.size}")
        if len(data) != end - start + 1:
            raise IOError(f"short range read: {len(data)} of {end - start + 1} bytes at {start}")
        return data, total

    def _get(self, start, end):
        return _retry(lambda: self._request(start, end), tries=self.retries, what=f"range {start}-{end}")[0]

    def _probe(self):
        _, total = _retry(lambda: self._request(0, 0), tries=self.retries, what="size probe")
        if total is None:
            raise CheckFailed("server gave no Content-Range total")
        return total

    # -- file protocol
    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        new = base + offset
        if new < 0:
            raise ValueError("negative seek")
        self._pos = new
        return new

    def read(self, n=-1):
        if n is None or n < 0 or self._pos + n > self.size:
            n = self.size - self._pos
        if n <= 0:
            return b""
        start, end = self._pos, self._pos + n  # [start, end)
        bs, be = self._buf_start, self._buf_start + len(self._buf)
        if bs <= start and end <= be:
            out = self._buf[start - bs:end - bs]
        elif n >= self.buf_bytes:
            out = b"".join(self._get(a, min(a + self.max_piece, end) - 1) for a in range(start, end, self.max_piece))
        else:
            stop = min(start + self.buf_bytes, self.size)
            self._buf, self._buf_start = self._get(start, stop - 1), start
            out = self._buf[:n]
        self._pos = end
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def _etag(h):
    v = h.get("x-linked-etag", "")
    return v.strip().removeprefix("W/").strip('"')


def read_era5_minimal(dest_path, url=None, expected_size=PINS[ERA5_FILE][1], expected_sha=PINS[ERA5_FILE][0],
                      expected_rows=ERA5_ROWS, **range_kw):
    """Read site, date and the six Minimal columns of ERA5.parquet by HTTP range requests, row group by row group, after
    checking the server's linked size and etag against the pinned revision. Writes dest_path; returns a dict of checks."""
    url = url or file_url(ERA5_FILE)
    hdr = _retry(lambda: _linked_headers(url), what="HEAD " + ERA5_FILE)
    size = int(hdr.get("x-linked-size", -1))
    etag = _etag(hdr)
    if size != expected_size:
        raise CheckFailed(f"ERA5 x-linked-size {size} != {expected_size}")
    if etag != expected_sha:
        raise CheckFailed(f"ERA5 x-linked-etag {etag!r} != {expected_sha}")
    f = HttpRangeFile(url, size=size, **range_kw)
    pf = pq.ParquetFile(f)
    cols = ["site", "date", *ERA5_MINIMAL]
    missing = [c for c in cols if c not in pf.schema_arrow.names]
    if missing:
        raise CheckFailed(f"ERA5 schema lacks {missing}")
    if pf.metadata.num_rows != expected_rows:
        raise CheckFailed(f"ERA5 rows {pf.metadata.num_rows} != {expected_rows}")
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part = dest_path.with_name(dest_path.name + ".part")
    n = 0
    writer = None
    try:
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=cols)
            if writer is None:
                writer = pq.ParquetWriter(part, t.schema)
            writer.write_table(t)
            n += t.num_rows
    finally:
        if writer is not None:
            writer.close()
    if n != expected_rows:
        part.unlink(missing_ok=True)
        raise CheckFailed(f"ERA5 rows read {n} != {expected_rows}")
    os.replace(part, dest_path)
    return {"x_linked_size": size, "x_linked_etag": etag, "rows": n, "row_groups": pf.num_row_groups,
            "columns": cols, "range_requests": f.n_requests, "dest": str(dest_path), "dest_md5": file_md5(dest_path)}


def check_feature_sets(path):
    fs = json.load(open(path))
    if sorted(fs["minimal"]) != sorted(ERA5_MINIMAL):
        raise CheckFailed(f"feature_sets.json minimal {fs['minimal']} != {list(ERA5_MINIMAL)}")
    return True


# ------------------------------------------------------------------ official loaders
def _to_date(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        s = s.astype("Int64").astype("string")
    return pd.to_datetime(s.astype("string"), format="%Y%m%d")


def _strip_prefix(site):
    """Official: x.split('_')[1] if there is an underscore else x (applied per unique value)."""
    mp = {x: (x.split("_")[1] if len(x.split("_")) > 1 else x) for x in site.unique()}
    return site.map(mp)


def load_targets_official(path, koppen, koppen_short):
    """Exactly the official load_targets(qc=True, all three targets); the flux columns are kept only for the dropna and then
    dropped. Returns (frame, counts). Frame columns: date, site, network, lat, lon, IGBP, Koppen, Koppen_short, QC."""
    avail = pq.read_schema(path).names
    need = ["TIMESTAMP", "site", "lat", "lon", "IGBP", *CB_FLUX_COLS, QC_COL]
    miss = [c for c in need if c not in avail]
    if miss:
        raise CheckFailed(f"targets file lacks {miss}")
    cols = need + (["network"] if "network" in avail else [])
    df = pd.read_parquet(path, columns=cols)
    return _targets_official_frame(df, koppen, koppen_short)


def _targets_official_frame(df, koppen, koppen_short):
    counts = {"raw_rows": int(len(df)), "raw_sites": int(df["site"].nunique())}
    df = df.replace(-9999, np.nan)
    df["TIMESTAMP"] = _to_date(df["TIMESTAMP"])
    df = df.rename(columns={"TIMESTAMP": "date"})
    df = df[df["date"] >= pd.to_datetime(DATE_CUTOFF)].copy()
    counts["after_date_rows"], counts["after_date_sites"] = int(len(df)), int(df["site"].nunique())
    df["lat"], df["lon"] = np.round(df["lat"].to_numpy(float), 3), np.round(df["lon"].to_numpy(float), 3)
    df["Koppen"] = df["site"].map(koppen)
    df["Koppen_short"] = df["site"].map(koppen_short)
    official = ["date", "site", "lat", "lon", "IGBP", "Koppen", "Koppen_short", *CB_FLUX_COLS, QC_COL]
    df = df[df[official].notna().all(axis=1)]            # the official dropna (network is not part of it)
    df = df.drop(columns=list(CB_FLUX_COLS))             # K5: flux values leave the frame here
    if "network" not in df.columns:
        df["network"] = "NA"
    df = df[["date", "site", "network", "lat", "lon", "IGBP", "Koppen", "Koppen_short", QC_COL]].reset_index(drop=True)
    assert_no_flux(df, "targets after load")
    counts["after_load_rows"], counts["after_load_sites"] = int(len(df)), int(df["site"].nunique())
    counts["qc1_after_load_rows"] = int((df[QC_COL] == 1.0).sum())
    return df, counts


def _features_frame(df, cols):
    df = df[["date", "site", *cols]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["site"] = _strip_prefix(df["site"])
    return df.drop_duplicates(subset=["date", "site"], keep="first").reset_index(drop=True)


def load_features_official(modis_path, era_path):
    """load_modis / load_era('minimal'): prefix strip, drop duplicate (date, site) keeping the first. Returns (modis, era)."""
    mod = _features_frame(pd.read_parquet(modis_path, columns=["site", "date", *MODIS_COLS]), MODIS_COLS)
    era = _features_frame(pd.read_parquet(era_path, columns=["site", "date", *ERA5_MINIMAL]), ERA5_MINIMAL)
    return mod, era


def join_complete(targets, modis, era):
    """Left joins on (date, site) as join_features; complete = all 18 predictor columns non-null."""
    n0 = len(targets)
    j = targets.merge(modis, how="left", on=["date", "site"], sort=False)
    j = j.merge(era, how="left", on=["date", "site"], sort=False)
    assert len(j) == n0, "join changed the row count (duplicate feature keys)"
    pred = list(PREDICTORS)
    j["complete"] = j[pred].notna().all(axis=1)
    cnt = {"join_rows": int(len(j)), "complete_rows": int(j["complete"].sum()),
           "complete_sites": int(j.loc[j["complete"], "site"].nunique()),
           "qc1_complete_rows": int((j["complete"] & (j[QC_COL] == 1.0)).sum()),
           "n_predictor_values_equal_minus9999": int((j[pred] == -9999).sum().sum())}
    return j, cnt


def per_site_table(joined):
    c = joined["complete"]
    qc = joined[QC_COL]
    t = joined.assign(_c=c, _q1=c & (qc == 1.0), _q05=c & (qc >= 0.5))
    g = t.groupby("site", sort=True)
    out = g.agg(network=("network", "first"), lat=("lat", "first"), lon=("lon", "first"), IGBP=("IGBP", "first"),
                Koppen=("Koppen", "first"), n_complete=("_c", "sum"), n_qc1=("_q1", "sum"), n_qc05=("_q05", "sum"))
    for k in ("n_complete", "n_qc1", "n_qc05"):
        out[k] = out[k].astype(int)
    out["eligible"] = out["n_qc1"] >= ELIGIBLE_MIN_QC1
    return out.reset_index()


# ------------------------------------------------------------------ roles
def _hav(lat1, lon1, lat2, lon2):
    from .controls import _haversine_km
    return _haversine_km(np.asarray(lat1, float)[:, None], np.asarray(lon1, float)[:, None],
                         np.asarray(lat2, float)[None, :], np.asarray(lon2, float)[None, :])


def assign_roles(per_site, ft_sites, radius_km=5.0):
    """calibration = eligible and id among the FLUXtrapolation ids; candidate = eligible and not FT; test = candidate more than
    radius_km (great circle) from every FT tower (FT coordinates) and every calibration tower (CarbonBench coordinates).
    Adds role, reason, nearest FT id / km, nearest calibration id / km (for candidates)."""
    ft = ft_sites.drop_duplicates("site_id").reset_index(drop=True)
    d = per_site.copy().reset_index(drop=True)
    in_ft = d["site"].isin(set(ft["site_id"]))
    elig = d["eligible"].astype(bool)
    d["role"] = np.where(elig & in_ft, "calibration", np.where(elig, "candidate", "ineligible"))
    for c in ("nearest_ft_id", "nearest_cal_id"):
        d[c] = ""
    for c in ("nearest_ft_km", "nearest_cal_km"):
        d[c] = np.nan
    d["reason"] = ""
    cand = np.nonzero((d["role"] == "candidate").to_numpy())[0]
    cal = np.nonzero((d["role"] == "calibration").to_numpy())[0]
    if len(cand):
        Dft = _hav(d.loc[cand, "lat"], d.loc[cand, "lon"], ft["tower_lat"], ft["tower_lon"])
        i = Dft.argmin(1)
        d.loc[cand, "nearest_ft_id"] = ft["site_id"].to_numpy()[i]
        d.loc[cand, "nearest_ft_km"] = Dft[np.arange(len(cand)), i]
        near_ft = d.loc[cand, "nearest_ft_km"].to_numpy() <= radius_km
        if len(cal):
            Dc = _hav(d.loc[cand, "lat"], d.loc[cand, "lon"], d.loc[cal, "lat"], d.loc[cal, "lon"])
            j = Dc.argmin(1)
            d.loc[cand, "nearest_cal_id"] = d["site"].to_numpy()[cal][j]
            d.loc[cand, "nearest_cal_km"] = Dc[np.arange(len(cand)), j]
            near_cal = d.loc[cand, "nearest_cal_km"].to_numpy() <= radius_km
        else:
            near_cal = np.zeros(len(cand), bool)
        excl = near_ft | near_cal
        reason = np.where(near_ft & near_cal, "within_radius_of_FT_and_calibration",
                          np.where(near_ft, "within_radius_of_FT", np.where(near_cal, "within_radius_of_calibration", "")))
        d.loc[cand, "reason"] = reason
        d.loc[cand, "role"] = np.where(excl, "excluded", "test")
    d.loc[d["role"] == "ineligible", "reason"] = "fewer_than_30_qc1_days"
    return d


def pairs_within(roles, radius_km=5.0):
    """Test towers within radius_km of each other: site_a, site_b, dist_km."""
    t = roles[roles["role"] == "test"].sort_values("site").reset_index(drop=True)
    rows = []
    if len(t) > 1:
        D = _hav(t["lat"], t["lon"], t["lat"], t["lon"])
        for a in range(len(t)):
            for b in range(a + 1, len(t)):
                if D[a, b] <= radius_km:
                    rows.append((t["site"][a], t["site"][b], float(D[a, b])))
    return pd.DataFrame(rows, columns=["site_a", "site_b", "dist_km"])


def k_rule(K_cal):
    """k = round(20 x K_cal / 167). Python's round (half to even) differs from half-up only at exact .5, which needs
    40 x K_cal divisible by 167 with an odd quotient; 167 is prime, so this cannot occur for 0 < K_cal < 167 x 20."""
    return int(round(20 * K_cal / 167))


def koppen_folds(cal_df, n_folds=10, seed=0):
    """cal_df has site and Koppen. Per Koppen main class in sorted order: sort the class's sites, shuffle them with ONE
    default_rng(seed) shared across classes, deal round-robin starting at the running offset carried across classes."""
    rng = np.random.default_rng(seed)
    offset, fold = 0, {}
    for cls in sorted(cal_df["Koppen"].unique()):
        sites = sorted(cal_df.loc[cal_df["Koppen"] == cls, "site"])
        order = rng.permutation(len(sites))
        for i, j in enumerate(order):
            fold[sites[j]] = (offset + i) % n_folds
        offset = (offset + len(sites)) % n_folds
    out = cal_df[["site", "Koppen"]].copy()
    out["fold"] = out["site"].map(fold)
    return out.sort_values("site").reset_index(drop=True)


def tower_vectors(joined, roles):
    """Raw means over complete-predictor days (any QC) of the 18 predictors for calibration and test towers, and the z-scored
    version using the calibration towers' mean and sd (ddof 0, sd <= 1e-8 -> 1). Returns (raw, z) indexed by site."""
    from .locality import zscore_nontest
    assert_no_flux(joined, "vector input")
    cal = set(roles.loc[roles["role"] == "calibration", "site"])
    tst = set(roles.loc[roles["role"] == "test", "site"])
    d = joined[joined["complete"] & joined["site"].isin(cal | tst)]
    raw = d.groupby("site")[list(PREDICTORS)].mean().reindex(sorted(cal | tst))
    z = zscore_nontest(raw, sorted(cal))
    assert_no_flux(raw, "raw vectors")
    return raw, z


# ------------------------------------------------------------------ K3b / K3c
def _pct_upper(v, codes, rng, n_boot):
    nc = int(codes.max()) + 1
    if nc < 2:
        return np.inf
    cs = np.bincount(codes, weights=v, minlength=nc)
    cc = np.bincount(codes, minlength=nc).astype(float)
    idx = rng.integers(0, nc, (n_boot, nc))
    return float(np.percentile(cs[idx].sum(1) / cc[idx].sum(1), 95))


def _t_upper(v, codes, rng, n_boot):
    nc = int(codes.max()) + 1
    if nc < 2:
        return np.inf
    cs = np.bincount(codes, weights=v, minlength=nc)
    cc = np.bincount(codes, minlength=nc).astype(float)

    def est_se(S, N):
        m = S.sum(-1) / N.sum(-1)
        r = S - m[..., None] * N
        return m, np.sqrt((r ** 2).sum(-1) * nc / (nc - 1)) / N.sum(-1)  # K3c: sqrt(C/(C-1) sum (S_c - m n_c)^2) / sum n_c

    m0, se0 = est_se(cs, cc)
    idx = rng.integers(0, nc, (n_boot, nc))
    mb, seb = est_se(cs[idx], cc[idx])
    t = (mb - m0) / np.where(seb > 0, seb, np.inf)
    return float(m0 - np.percentile(t, 5) * se0)


def k3b_size(contrasts, codes, n_target, n_rep=500, n_boot=4000, seed=1, band=K3B_BAND, recentre=True):
    """Size of condition (a) at the boundary null: the per-tower contrasts are shifted to mean zero (point mass, shape and
    within-cluster dependence kept), whole 50-km clusters are resampled until n_target towers are reached, and the 95th
    percentile bound (K3b) and the studentized bound (K3c) are tested against 0. Returns rejection rates and band checks."""
    v = np.asarray(contrasts, float)
    codes = np.asarray(codes)
    v0 = v - v.mean() if recentre else v  # recentre=False only for the planted-shift power test
    clusters = [np.nonzero(codes == c)[0] for c in range(int(codes.max()) + 1)]
    rng = np.random.default_rng(seed)
    rej_p = rej_t = 0
    sizes = []
    for _ in range(n_rep):
        vals, labs, n, k = [], [], 0, 0
        while n < n_target:
            c = clusters[rng.integers(len(clusters))]
            vals.append(v0[c])
            labs.append(np.full(len(c), k))
            n += len(c)
            k += 1
        vv, cc_ = np.concatenate(vals), np.concatenate(labs)
        sizes.append(len(vv))
        rej_p += _pct_upper(vv, cc_, rng, n_boot) < 0
        rej_t += _t_upper(vv, cc_, rng, n_boot) < 0
    rp, rt = rej_p / n_rep, rej_t / n_rep
    return {"rej_percentile": rp, "rej_studentized": rt, "n_rep": n_rep, "n_boot": n_boot, "n_target": int(n_target),
            "mean_resampled_towers": float(np.mean(sizes)), "band": list(band),
            "in_band_percentile": bool(band[0] <= rp <= band[1]), "in_band_studentized": bool(band[0] <= rt <= band[1])}


def k3b_inputs(per_tower_csv, sites_df, rule="C_k20", radius_km=50.0):
    """Per-tower contrasts of a 03f cell, deficit(coverage) - deficit(coverage_wm), and their 50-km cluster codes
    (clusters from the FLUXtrapolation tower coordinates in data/daily/sites.csv)."""
    from . import controls as ct
    from .property import deficit_per_tower
    p = pd.read_csv(per_tower_csv)
    r = p[p["rule"] == rule].copy()
    r["diff"] = deficit_per_tower(r["coverage"]) - deficit_per_tower(r["coverage_wm"])
    cmap = ct.geo_clusters(sites_df, r["site_id"].tolist(), radius_km)
    d, codes = ct._prep(r[["site_id", "diff"]], cmap)
    return d["site_id"].tolist(), d["diff"].to_numpy(float), np.asarray(codes)


def k3_verdict(cells):
    """cells: {name: k3b_size dict}. K3B_PASS if every cell's percentile rate is in band; else K3C_PASS if every cell's
    studentized rate is; else FAIL_RETURN_TO_PI."""
    if all(c["in_band_percentile"] for c in cells.values()):
        return "K3B_PASS"
    if all(c["in_band_studentized"] for c in cells.values()):
        return "K3C_PASS"
    return "FAIL_RETURN_TO_PI"


# ------------------------------------------------------------------ power (design note section 7)
Z95 = 1.645
Z80 = 0.8416
_N03F = 167
_RATIO_NOTE = {"spatial": 1.03, "TA40": 1.20}
ANCHOR_03F = {  # effect, tower CI (2.5%, 97.5%), 50-km ratio
    "spatial": (0.001592, (-0.003516, -0.000012), 1.03),
    "TA40": (0.001437, (-0.003052, -0.000107), 1.20),
}
ANCHOR_NOES = {"spatial": 0.001034, "TA40": 0.000994}
ANCHOR_03E = {"spatial": (0.001564, 0.000870), "TA40": (0.000751, 0.001604)}  # effect, 50-km SE at n = 40


def _power(effect, se):
    return 1.0 - NormalDist().cdf(Z95 - effect / se)


def power_table(n_test):
    """Four anchors of the design note, per cell (spatial / TA40): effect, SE at n_test, one-sided 0.05 power; MDE80 for the
    03f anchor. SE(03f) = (CI width / 3.92) x sqrt(167 / n) x ratio; SE(03e) = SE40 x sqrt(40 / n)."""
    rows = []
    for cell, (eff, (lo, hi), ratio) in ANCHOR_03F.items():
        se = (hi - lo) / 3.92 * np.sqrt(_N03F / n_test) * ratio
        rows.append(("03f_effect", cell, eff, se, _power(eff, se), (Z95 + Z80) * se))
        e2 = ANCHOR_NOES[cell]
        rows.append(("03f_without_ES-LJu", cell, e2, se, _power(e2, se), np.nan))
        rows.append(("half_03f_effect", cell, eff / 2, se, _power(eff / 2, se), np.nan))
    for cell, (eff, se40) in ANCHOR_03E.items():
        se = se40 * np.sqrt(40 / n_test)
        rows.append(("03e_held_out", cell, eff, se, _power(eff, se), np.nan))
    out = pd.DataFrame(rows, columns=["anchor", "cell", "effect", "se", "power", "mde80"])
    out.insert(0, "n_test", int(n_test))
    return out
