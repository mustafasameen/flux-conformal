"""Reader for stage 03f-B. Reads FC_RUN_ROOT/<cell>/<rule>[_noESLJu]/summary.json and the 03f-A rules.csv
(FC_REF_ROOT) and prints the registered verdicts B1-B3 and the B4 table. Writes FC_RUN_ROOT/read.txt. No computation on data rows."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

CELLS = ["spatial_GPP", "spatial_ET", "TA40_GPP", "TA40_ET"]
RULES = ["geo_k20", "E_k20", "C_k20"]
ALPHA_B = 0.05 / 12


def main():
    root = Path(os.environ.get("FC_ROOT", "."))
    run = Path(os.environ.get("FC_RUN_ROOT", str(root / "runs/stage03f_B")))
    ref_root = Path(os.environ.get("FC_REF_ROOT", str(root / "runs/stage03f_A")))
    rows, missing = [], []
    for c in CELLS:
        ref = pd.read_csv(ref_root / c / "rules.csv").set_index("rule")
        for r in RULES + (["C_k20_noESLJu"] if c.endswith("GPP") else []):
            p = run / c / r / "summary.json"
            if not p.exists():
                missing.append(f"{c}/{r}")
                continue
            s = json.loads(p.read_text())
            base = r.replace("_noESLJu", "")
            ka = s.get("known_answer") or {}
            rows.append({"cell": c, "rule": r, "n_perm": s["n_perm"], "towers": s["towers"], "obs_rho": s["obs_rho"],
                         "perm_rho_mean": s["perm_rho_mean"], "perm_rho_sd": s["perm_rho_sd"], "p_rho": s["p_rho"],
                         "obs_con": s["obs_contrast"], "perm_con_mean": s["perm_con_mean"], "perm_con_sd": s["perm_con_sd"],
                         "p_con": s["p_con"], "fallback": s["obs_n_fallback"],
                         # 03f-A has no CI for the ES-LJu-out rows: show NaN there, never the full-sample bound (L1-4)
                         "A_con_hi": float("nan") if r.endswith("_noESLJu") else float(ref.loc[base, "con_hi"]),
                         "ka_ok": ka.get("ok") if ka else None})
    lines = [f"03f-B read: {len(rows)} of 14 rule-cells present" + (f"; MISSING {missing}" if missing else "")]
    if not rows:
        print("\n".join(lines))
        return 1
    df = pd.DataFrame(rows)
    bad_ka = df[(df["ka_ok"].notna()) & (df["ka_ok"] == False)]  # noqa: E712
    lines.append(f"KNOWN ANSWER (identity = 03f-A): {'PASS' if bad_ka.empty else 'FAIL ' + str(list(bad_ka['cell'] + '/' + bad_ka['rule']))}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        lines.append(df.drop(columns=["ka_ok"]).to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    def main_row(c, r):
        x = df[(df["cell"] == c) & (df["rule"] == r)]
        return None if x.empty else x.iloc[0]

    def gate(m):
        """The registered pass rule; for C_k20 in a GPP cell it includes the ES-LJu-out condition (L1-4)."""
        ok = (m["p_con"] <= ALPHA_B) and (m["A_con_hi"] < 0)
        if m["rule"] == "C_k20" and m["cell"].endswith("GPP"):
            rb = main_row(m["cell"], "C_k20_noESLJu")
            ok = ok and rb is not None and rb["p_con"] <= 0.05
        return bool(ok)

    b1 = []
    for c in ["spatial_GPP", "TA40_GPP"]:
        m, rb = main_row(c, "C_k20"), main_row(c, "C_k20_noESLJu")
        if m is None or rb is None:
            b1.append(f"{c}: incomplete")
            continue
        ok = gate(m)
        b1.append(f"{c}: {'PASS' if ok else 'fail'} (p_con {m['p_con']:.4f} vs {ALPHA_B:.4f}; 03f-A con_hi {m['A_con_hi']:+.5f}; "
                  f"ES-LJu-out p_con {rb['p_con']:.4f} vs 0.05)")
    b1_pass = any(s.split(": ")[1].startswith("PASS") for s in b1)
    lines.append(f"B1 (C_k20 passes in at least one GPP cell): {'PASS' if b1_pass else 'FAIL'}; " + "; ".join(b1))
    e = df[df["rule"] == "E_k20"]
    b2_ok = (len(e) == 4) and bool((e["p_con"] > 0.05).all())
    lines.append(f"B2 (E_k20 p_con > 0.05 in all four cells): {'PASS' if b2_ok else 'FAIL'}; "
                 + ", ".join(f"{r.cell} {r.p_con:.4f}" for r in e.itertuples()))
    g = main_row("spatial_GPP", "geo_k20")
    lines.append("B3 (geo_k20 p_rho <= 0.05/12 in spatial GPP): "
                 + ("incomplete" if g is None else f"{'PASS' if g['p_rho'] <= ALPHA_B else 'FAIL'} (p_rho {g['p_rho']:.4f})"))
    passing = [f"{m['cell']}/{m['rule']}" for _, m in df[~df["rule"].str.endswith("_noESLJu")].iterrows() if gate(m)]
    rank = [f"{r.cell}/{r.rule}" for r in df[~df["rule"].str.endswith("_noESLJu")].itertuples() if r.p_rho <= ALPHA_B]
    lines.append(f"Content-specific deficit gain (registered rule: p_con <= {ALPHA_B:.4f}, 03f-A con_hi < 0, and for C_k20 in GPP "
                 f"ES-LJu-out p_con <= 0.05): {', '.join(passing) or 'none'}")
    lines.append(f"Rank information beyond random geometry (p_rho <= {ALPHA_B:.4f}): {', '.join(rank) or 'none'}")
    txt = "\n".join(lines)
    print(txt)
    (run / "read.txt").write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
