"""Font discovery shared by slidekit, figkit and check_deck.

macOS ships most good faces inside .ttc collections. python-pptx only needs the family
name, but text measurement (check_deck) and matplotlib (figkit) need the exact face, and
matplotlib only indexes the FIRST face of a collection (Avenir Next -> Bold only). This
module indexes every face once and caches the result.
"""
import json
import logging
import os
from pathlib import Path

logging.getLogger("fontTools").setLevel(logging.ERROR)  # some system fonts have odd post tables

FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental",
             "/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
CACHE = Path(os.path.expanduser("~/.cache/slide-making"))
INDEX = CACHE / "fontindex.json"


def _scan():
    from fontTools.ttLib import TTCollection, TTFont
    faces = []
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            path = os.path.join(d, fn)
            low = fn.lower()
            try:
                if low.endswith((".ttc", ".otc")):
                    fonts = list(enumerate(TTCollection(path, lazy=True).fonts))
                elif low.endswith((".ttf", ".otf")):
                    fonts = [(0, TTFont(path, lazy=True))]
                else:
                    continue
            except Exception:
                continue
            for idx, f in fonts:
                try:
                    name = f["name"]
                    fam1 = name.getDebugName(1) or ""
                    fam16 = name.getDebugName(16) or fam1
                    sub = (name.getDebugName(17) or name.getDebugName(2) or "").lower()
                    weight = f["OS/2"].usWeightClass if "OS/2" in f else 400
                    faces.append(dict(path=path, index=idx, family=fam16, legacy=fam1,
                                      sub=sub, weight=weight,
                                      italic=("italic" in sub or "oblique" in sub),
                                      glyf="glyf" in f))
                except Exception:
                    continue
    return faces


def faces():
    if INDEX.exists():
        try:
            return json.loads(INDEX.read_text())
        except Exception:
            pass
    data = _scan()
    CACHE.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(data))
    return data


def installed(family):
    fl = family.lower()
    return any(fl in (f["family"].lower(), f["legacy"].lower()) for f in faces())


def first_available(candidates):
    for c in candidates:
        if installed(c):
            return c
    return candidates[-1]


def resolve(family, bold=False, italic=False):
    """(path, index) of the face PowerPoint would pick for family + bold/italic."""
    fl = family.lower()
    pool = [f for f in faces() if f["legacy"].lower() == fl] or \
           [f for f in faces() if f["family"].lower() == fl]
    if not pool:
        return None
    # A legacy family such as "Avenir Next Demi Bold" already fixes the weight.
    legacy_exact = any(f["legacy"].lower() == fl and f["family"].lower() != fl for f in pool)
    want = 700 if bold and not legacy_exact else (pool[0]["weight"] if legacy_exact else 400)
    cands = [f for f in pool if f["italic"] == italic] or pool
    best = min(cands, key=lambda f: (abs(f["weight"] - want),
                                     "condensed" in f["sub"], "narrow" in f["sub"]))
    return best["path"], best["index"]


_CMAPS = {}


def cmap(family, bold=False):
    """Set of code points the face PowerPoint would use can draw (None if unknown)."""
    face = resolve(family, bold)
    if face is None:
        return None
    if face not in _CMAPS:
        from fontTools.ttLib import TTFont
        f = TTFont(face[0], fontNumber=face[1], lazy=True)
        _CMAPS[face] = set(f.getBestCmap() or {})
    return _CMAPS[face]


def register_matplotlib(family):
    """Make every face of `family` visible to matplotlib (extracts .ttc members once)."""
    from matplotlib import font_manager as fm
    fl = family.lower()
    pool = [f for f in faces() if fl in (f["family"].lower(), f["legacy"].lower())]
    out = CACHE / "faces"
    out.mkdir(parents=True, exist_ok=True)
    for f in pool:
        if not f["glyf"]:
            continue
        if f["path"].lower().endswith((".ttf", ".otf")):
            fm.fontManager.addfont(f["path"])
            continue
        dst = out / f"{Path(f['path']).stem}-{f['index']}.ttf"
        if not dst.exists():
            from fontTools.ttLib import TTCollection
            font = TTCollection(f["path"]).fonts[f["index"]]
            # Normalise the family so matplotlib groups weights under one name.
            for rec in font["name"].names:
                if rec.nameID == 1:
                    rec.string = f["family"]
                if rec.nameID == 2:
                    rec.string = f["sub"].title() or "Regular"
            font.save(str(dst))
        fm.fontManager.addfont(str(dst))
    return bool(pool)
