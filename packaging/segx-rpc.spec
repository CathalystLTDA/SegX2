# PyInstaller spec for the frozen engine sidecar used by SegX Native.
# Build (from the repo root):  uv run pyinstaller packaging/segx-rpc.spec --noconfirm
from PyInstaller.utils.hooks import collect_all, copy_metadata

datas, binaries, hiddenimports = [], [], []

# Packages with native libraries / data that the stock hooks miss or only half-cover.
for pkg in ["segx", "quackosm", "osmium", "pandana", "igraph", "geoarrow", "duckdb", "pyogrio", "pyproj", "rasterio"]:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Libraries (osmnx, quackosm, ...) read their own version through importlib.metadata
# at runtime, so ship the dist-info of segx and its whole dependency tree.
datas += copy_metadata("segx", recursive=True)

a = Analysis(
    ["segx_rpc_entry.py"],
    pathex=[".."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "IPython", "jupyter", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="segx-rpc",
    console=True,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="segx-rpc", upx=False)
