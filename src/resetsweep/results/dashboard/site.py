"""The dashboard as a static website: the same `index.html` and `app.js` as the claude.ai page,
run by `standalone.js` (the part of the page type's runtime they use) with `standalone.css` (its
colours, sizes and fonts), and the datasets the page reads as `data/<id>.json`. The folder needs
no server code and no account: put it on any static host.

`write_site(conn, out_dir)` writes:

- `index.html`: a full document around the page, with d3 from cdnjs (`D3_URL`, pinned) and the
  runtime loaded before `app.js`;
- `app.js`, `standalone.js`, `standalone.css`, copied as they are;
- `data/<id>.json` for each of `SITE_DATASETS`, as `export_datasets` writes them.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Final

from resetsweep.results.dashboard.datasets import PAGE_TITLE, export_datasets

_HERE: Final = Path(__file__).parent
D3_URL: Final = "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"
FONTS_URL: Final = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600"
    "&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap"
)
# The datasets the page reads, directly or through a calc (a test checks this against the page).
SITE_DATASETS: Final = (
    "arm_rounds",
    "contrasts",
    "curves",
    "funnel",
    "glossary",
    "leaderboard_r0",
    "leaderboard_r1",
    "leaderboard_r2",
    "method_effect",
    "method_price",
    "overall",
    "runs",
    "score_effect",
    "score_pairs",
    "snapshot",
    "time_arms",
    "time_curves",
    "verdicts",
)
_COPIED: Final = ("app.js", "standalone.js", "standalone.css")


def _document(page: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"<title>{PAGE_TITLE}</title>\n"
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        f'<link rel="stylesheet" href="{FONTS_URL}">\n'
        '<link rel="stylesheet" href="standalone.css">\n'
        f'<script src="{D3_URL}"></script>\n'
        '<script src="standalone.js"></script>\n'
        "</head>\n<body>\n"
        f'<div id="dash-root">\n{page}\n</div>\n'
        "</body>\n</html>\n"
    )


def write_site(conn: sqlite3.Connection, out_dir: Path) -> list[Path]:
    """Write the static site into `out_dir` (created when missing; files it writes are
    replaced) and return the files written. Datasets an earlier build left in `data/` that
    the page no longer reads are removed, so a published folder holds no stale data; other
    files are left alone. Raises what `export_datasets` raises."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(exist_ok=True)
    for old in data_dir.glob("*.json"):
        if old.stem not in SITE_DATASETS:
            old.unlink()
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        exported = {f.id: f.path for f in export_datasets(conn, Path(tmp))}
        missing = sorted(set(SITE_DATASETS) - exported.keys())
        if missing:
            raise ValueError(
                f"the export wrote no {missing}: SITE_DATASETS is out of date"
            )
        for dataset in SITE_DATASETS:
            target = data_dir / f"{dataset}.json"
            shutil.copyfile(exported[dataset], target)
            written.append(target)
    for name in _COPIED:
        target = out_dir / name
        shutil.copyfile(_HERE / name, target)
        written.append(target)
    page = (_HERE / "index.html").read_text(encoding="utf-8")
    index = out_dir / "index.html"
    index.write_text(_document(page), encoding="utf-8")
    written.append(index)
    return written
