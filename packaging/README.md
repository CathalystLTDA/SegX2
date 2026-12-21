# Freezing the engine (segx-rpc) — Windows spike, 2026-12-16

The JSON-RPC sidecar that SegX Native ships is frozen with PyInstaller (one-folder
mode). The app looks for it at `resources/segx-rpc/segx-rpc(.exe)` when packaged
(`SegX-Native/src/main/engine/stdio.ts`, `sidecarCommand`).

## Build

```powershell
uv pip install pyinstaller
uv run --no-sync pyinstaller packaging/segx-rpc.spec --noconfirm --distpath build/dist --workpath build/work
```

Output: `build/dist/segx-rpc/` (`segx-rpc.exe` + `_internal/`). About 2–3 min.

## Smoke test

```powershell
# frozen binary, with PATH reduced to system tools (no uv / Python visible)
# on macOS the binary is build/dist/segx-rpc/segx-rpc (no .exe)
uv run --no-sync python packaging/smoke_rpc.py build/dist/segx-rpc/segx-rpc.exe [request.json ...]
# same requests against the unfrozen engine, for comparison
uv run --no-sync python packaging/smoke_rpc.py --dev [request.json ...]
```

## What the spike found (Windows 10, Python 3.11.9, PyInstaller 6.22.3)

| Check | Result |
|---|---|
| Build | Passes; the only warning is `scipy.special._cdflib` (harmless) |
| Handshake (`ready`, `ping`, `describe`) with no uv/Python on PATH | OK; `ready` in ~1 s warm, ~3 s cold |
| Full Porto Alegre run (IBGE 200 m grid, 150-origin synthetic OD, Sul `.osm.pbf`, walk + drive) | OK: all 19 stages, 155 output files, ~4.4 min — same wall time as unfrozen |
| QuackOSM / osmium worker processes from the PBF | OK (`multiprocessing.freeze_support()` in `serve()` does its job) |
| Figures incl. contextily basemap | OK after collecting `rasterio` |
| Windows Defender scan of the folder | No threats |
| Size | 512 MB on disk, 3 577 files (largest: pyarrow 73 MB, rasterio.libs 52, scipy 49, pyogrio.libs 46, numpy.libs 37, duckdb 36) |

Fixes the spec needed beyond the stock hooks:

1. `copy_metadata("segx", recursive=True)` — osmnx (and others) read their own
   version via `importlib.metadata`; without dist-info the run dies at
   `build_networks` with "No package metadata was found for osmnx".
2. `collect_all("rasterio")` — contextily's basemap imports `rasterio.serde`,
   which the hook misses (the run still finished, maps without basemap).

## Frozen vs unfrozen results

Frozen and unfrozen outputs differ by ±1 segment in ~15 000 and in the 6th
decimal of summary metrics — **but two unfrozen runs differ from each other by
the same amount**. The variation is pre-existing run-to-run nondeterminism in
the engine (likely tie-breaking between equal-cost paths or set/dict iteration
order), not a freezing artefact. Worth fixing separately for reproducibility.

## Not covered yet

- macOS (needs a macOS runner; codesign + notarization of every `.so`/`.dylib`).
- Running the frozen binary from inside SegX Native (needs an override such as
  `SEGX_RPC_BIN` in `stdio.ts`, or a packaged build via electron-builder).
- Overpass (no PBF) and GTFS / transit paths.
- A clean machine with no Visual C++ runtime installed.
- Size trimming (excluding unused heavy modules, e.g. `tables`, `sklearn` parts).
