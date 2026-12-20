"""Stage 05c reader: prints the artifact banner, the validity block, the known answers, the primary with its three
conditions and the verdict sentence, and the secondaries table. Exit 1 if validity or a known answer failed (or the stored verdict
differs from the registered reporting rule applied to the stored numbers).
Usage: python stages/05c_read.py [RUN_DIR]   (default $FC_RUN or runs/stage05c_cb_test/GPP under FC_ROOT)."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

from fluxcp import cbtest  # noqa: E402


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _f(x):
    return f"{x:+.6f}" if isinstance(x, (int, float)) else str(x)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(os.environ.get("FC_ROOT", str(HERE)))
    run = Path(argv[0] if argv else os.environ.get("FC_RUN", str(root / "runs" / "stage05c_cb_test" / "GPP")))
    rc = 0
    for name in ("summary.json", "known_answers.json"):
        p = run / name
        if not p.exists():
            print(f"MISSING {p}")
            return 1
        print(f"ARTIFACT {p} mtime={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))} md5={_md5(p)}")
    s = json.loads((run / "summary.json").read_text())
    ka = json.loads((run / "known_answers.json").read_text())
    print(f"target={s['target']} k={s['k']} calibration towers={s['n_calibration_towers']} test towers={s['n_test_towers']} "
          f"clusters={s['n_clusters']} n_trees={s['n_trees']} smoke={s['smoke']} dry={s['dry']}")
    print("\nVALIDITY (a run failing any is not read)")
    for k, c in s["validity"]["checks"].items():
        print(f"  {'PASS' if c['pass'] else 'FAIL'} {k}: value {c['value']} limit {c['limit']}")
        rc = rc or (0 if c["pass"] else 1)
    print("\nKNOWN ANSWERS")
    if ka.get("skip_k1"):
        print("  K1 SKIPPED (dry run: FC_SKIP_K1=1)")
    else:
        for cell, r in ka["k1"].items():
            if isinstance(r, dict):
                print(f"  K1 {cell}: contrast {_f(r['mean_contrast'])} expected {_f(r['expected'])} diff {r['abs_diff']:.2e} {'PASS' if r['pass'] else 'FAIL'}")
    print(f"  K1b ({ka['k1b']['source']}): {'PASS' if ka['k1b']['pass'] else 'FAIL'}")
    print(f"  K1c ({ka['k1c']['source']}): {'PASS' if ka['k1c']['pass'] else 'FAIL'} (b diff {ka['k1c']['b']['abs_diff']:.2e}, c diff {ka['k1c']['c']['abs_diff']:.2e})")
    print(f"  K2 planted: U {_f(ka['k2']['U'])} {'PASS' if ka['k2']['pass'] else 'FAIL'}")
    print(f"  K3 null: rejection rate {ka['k3']['rejection_rate']:.3f} over {ka['k3']['n_rep']} (gated {ka['k3']['gated']}), mean contrast "
          f"{_f(ka['k3']['mean_contrast'])} {'PASS' if ka['k3']['pass'] else 'FAIL'}")
    if not ka["all_pass"]:
        rc = 1
    p = s["primary"]
    print("\nPRIMARY (one-sided alpha 0.05; PASS needs all three)")
    print(f"  contrast m = {_f(p['m'])}  SE = {_f(p['se'])}  two-sided 90% studentized interval [{_f(p['L'])}, {_f(p['U'])}]")
    cd = {x: ("not evaluated (validity failed)" if v is None else v) for x, v in s["conditions"].items()}
    print(f"  (a) studentized upper bound U < 0: {_f(p['U'])} -> {cd['a']}")
    print(f"  (b) without tower {p['b']['tower']} (per-tower contrast {_f(p['b']['tower_contrast'])}), c rematched: {_f(p['b']['contrast'])} -> {cd['b']}")
    print(f"  (c) without cluster {p['c']['cluster']} ({len(p['c']['cluster_towers'])} towers: {', '.join(p['c']['cluster_towers'])}), c rematched: "
          f"{_f(p['c']['contrast'])} -> {cd['c']}")
    rep = cbtest.reporting(s)
    if rep["verdict"] != s["verdict"]:
        print(f"MISMATCH stored verdict {s['verdict']} != recomputed {rep['verdict']}")
        rc = 1
    print(f"\nVERDICT {rep['verdict']}: {rep['sentence']}")
    sec = run / "secondaries.csv"
    if sec.exists():
        import pandas as pd
        d = pd.read_csv(sec)
        print("\nSECONDARIES (descriptive; none tested for the claim)")
        for r in d.itertuples():
            print(f"  {r.id} {r.item}: {r.value}  {'' if pd.isna(r.detail) else r.detail}")
    else:
        print("\nsecondaries.csv missing")
        rc = 1
    return rc


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    os._exit(_rc)
