#!/bin/bash
# Rebuild the deck: fill the generated graphics into slides.src.html, then build one HTML file.
# Edit slides.src.html (text, tables, charts), theme.json (look) or extra.css; never the built file.
set -e
cd "$(dirname "$0")"
SK=${SKILL_DIR:?set SKILL_DIR to the folder of the slide-report build scripts}
python3 - <<'PY'
from pathlib import Path
s = Path("slides.src.html").read_text()
s = s.replace("{{STRIP}}", Path("strip.svg.html").read_text()).replace("{{PORTRAIT}}", Path("portrait.b64").read_text().strip()).replace("{{CONVERGENCE}}", Path("convergence.svg.html").read_text())
Path("slides.html").write_text(s)
PY
python3 "$SK/scripts/build_deck.py" slides.html --theme theme.json --css extra.css -o findings_report.html
