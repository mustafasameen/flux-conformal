"""Style options. Colors are hex without '#'. Fonts are preference lists; the first
installed family wins (see _fonts.first_available)."""

# Okabe-Ito / Wong (Nature Methods 8, 441, 2011): color-blind safe, the palette Nature recommends.
OKABE = ["0072B2", "E69F00", "009E73", "CC79A7", "56B4E9", "D55E00", "F0E442"]

STYLES = {
    # The approved look (Toolformer deck, Sep 2026). Default.
    "editorial": dict(
        name="Editorial",
        use="Default. Paper talks, lab meetings, lectures, most decks.",
        sans=["Avenir Next", "Helvetica Neue", "Arial"],
        title=None,
        serif=["Charter", "Georgia"],
        mono=["Menlo", "Courier New"],
        bg="FFFFFF", title_bg="F7F7F5",
        ink="14181C", body="3A4046", muted="8A9199", hair="E3E5E8", rule="B8BEC5",
        accent="1F6F78", highlight="C9701F",
        greys=["CBCFD4", "A6ADB5", "6B7280"],
        categorical=OKABE,
        colored_text=True,
    ),
    # Journal-figure look: black type, Okabe-Ito keys, emphasis by weight and keylines.
    "nature": dict(
        name="Nature",
        use="Research talks built around paper figures; matches Nature-style panels.",
        sans=["Helvetica Neue", "Helvetica", "Arial"],
        title=None,
        serif=["Charter", "Georgia"],
        mono=["Menlo", "Courier New"],
        bg="FFFFFF", title_bg="FFFFFF",
        ink="1A1A1A", body="333333", muted="6B7280", hair="E2E5E8", rule="B8BEC5",
        accent="0072B2", highlight="D55E00",
        greys=["C4C8CC", "9AA7B2", "5B6B7A"],
        categorical=OKABE,
        colored_text=False,
    ),
    # Serif headlines on warm paper. Calmer, more literary.
    "paper": dict(
        name="Paper",
        use="Reading groups, teaching, policy or qualitative talks.",
        sans=["Avenir Next", "Helvetica Neue", "Arial"],
        title=["Charter", "Georgia"],
        serif=["Charter", "Georgia"],
        mono=["Menlo", "Courier New"],
        bg="FBFAF7", title_bg="F3F0E9",
        ink="1F1B16", body="3D3832", muted="8C857B", hair="E6E1D8", rule="C9C2B6",
        accent="2B4C7E", highlight="B5452B",
        greys=["D9D3C9", "B5AEA3", "7A746B"],
        categorical=OKABE,
        colored_text=True,
    ),
    # UF brand (UF Engineering brand page): Blue 0021A5, Orange FA4616, Dark Blue 002657.
    # Brand type since fall 2024 is IBM Plex Sans / Source Serif / IBM Plex Mono (free, Google
    # Fonts). Not installed by default; falls back to Helvetica Neue / Charter / Menlo.
    "uf": dict(
        name="UF",
        use="Talks given as UF: conferences, department seminars, outreach.",
        sans=["IBM Plex Sans", "Helvetica Neue", "Arial"],
        title=None,
        serif=["Source Serif 4", "Source Serif Pro", "Charter"],
        mono=["IBM Plex Mono", "Menlo"],
        bg="FFFFFF", title_bg="FFFFFF",
        ink="002657", body="343A40", muted="7C8288", hair="E3E5E8", rule="BBBDC0",
        accent="0021A5", highlight="FA4616",
        greys=["D5D7DA", "BBBDC0", "6B7280"],
        categorical=["0021A5", "FA4616", "56B4E9", "009E73", "F2A900", "6A2A60"],
        colored_text=True,
    ),
    # Conference-poster look (SIGSPATIAL 2026 posters he liked; added 2026-11-04). Opt-in.
    # Bold tight Helvetica Neue headings, black title band, grey stat tiles with the subject
    # tile inverted, a one-hue blue ramp for heatmaps, one vermillion alert color.
    "poster": dict(
        name="Poster",
        use="Posters, collaborator and discussion decks, and talks when the poster look is asked for.",
        sans=["Helvetica Neue", "Helvetica", "Arial"],
        title=None,
        serif=["Charter", "Georgia"],
        mono=["Menlo", "Courier New"],
        bg="FFFFFF", title_bg="FFFFFF",
        ink="111111", body="2B2B2B", muted="6B7280", hair="E2E5E8", rule="B8BEC5",
        accent="0072B2",          # Okabe blue: structure and the data ramp
        highlight="111111",       # the subject is black, like the inverted tile
        alert="D55E00",           # Okabe vermillion, for one or two critical numbers or words
        greys=["C4C8CC", "9AA7B2", "5B6B7A"],
        # ColorBrewer Blues (single hue, light to dark) for heatmap cells.
        seq=["F7FBFF", "DEEBF7", "C6DBEF", "9ECAE1", "6BAED6", "4292C6", "2171B5", "08519C",
             "08306B"],
        tile="F2F3F5", tile_label="6B7280",          # light grey tiles and contribution strip
        band="111111", band_text="FFFFFF", band_muted="B8BEC5",   # title band
        title_tracking=-0.02,     # em per character: tight bold headlines
        title_band=True,          # 16:9 title slide gets the black band too
        tile_value="accent", tile_align="center",  # S-67 tiles: blue regular figures, centered
        categorical=OKABE,
        colored_text=False,       # no colored text ...
        alert_text=True,          # ... except alert spans
    ),
}


def get(name):
    if name not in STYLES:
        raise KeyError(f"unknown style {name!r}; choose from {sorted(STYLES)}")
    return STYLES[name]
