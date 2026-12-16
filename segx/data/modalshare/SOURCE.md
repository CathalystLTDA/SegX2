# ModalShare — bundled copy

- **What:** `ModalShare.csv`, the modal share of trips to work in 1,253 metropolitan areas
  (3,442 observations), plus the upstream `README.md` (variable descriptions) and `CITATION.cff`.
- **From:** https://github.com/rafaelprietocuriel/modalshare
  @ `d04f9b348ace372fd6c8127172c5ba0d2678903f`, copied unchanged on 2026-12-16.
- **Cite as:** R. Prieto-Curiel and J. P. Ospina, "The ABC of mobility", *Environment
  International* 185 (2024) 108541. The dataset compiles many sources; each row names its own
  (`DataSource`, `DataLink`).
- **Licence:** the upstream repository declares none (no LICENSE file; `CITATION.cff` asks for
  citation). The SegX project decided on 2026-12-16 to bundle it with full attribution; a request
  for an explicit licence to the authors is recommended (contacts in `CITATION.cff`).
- **Used by:** `segx/data/mode_shares.py` (default mode split for OD files without a mode column).
  Do not edit the CSV: to update it, copy a newer upstream commit and change
  `MODALSHARE_COMMIT` there.
