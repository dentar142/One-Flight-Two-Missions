"""Local vector export of the two HTML templates. Requires Chromium and PyMuPDF."""
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

def print_page(page: Path, target: Path, fonts: Path) -> None:
    browsers = ("chromium", "chromium-browser", "google-chrome", "microsoft-edge")
    exe = os.environ.get("CHROME") or next((shutil.which(s) for s in browsers if shutil.which(s)), None)
    if not exe:
        raise RuntimeError("Set CHROME to the path of your Chromium-based browser.")
    rules = []
    for suffix, weight, style in [("Bold",700,"normal"), ("BoldItalic",700,"italic"),
                                  ("Italic",400,"italic"), ("Regular",400,"normal"),
                                  ("SemiBold",600,"normal")]:
        uri = (fonts / ("RobotoSerif-" + suffix + ".ttf")).resolve().as_uri()
        rules.append('@font-face{font-family:"Roboto Serif";font-weight:%d;font-style:%s;src:url("%s")}' %
                     (weight, style, uri))
    content = page.read_text(encoding="utf-8")
    page.write_text(content.replace("<style>", "<style>" + "".join(rules), 1), encoding="utf-8")
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pdf = Path(tmp) / "panel.pdf"
        command = [exe, "--headless", "--disable-gpu", "--disable-background-networking",
                   "--no-first-run", "--no-default-browser-check", "--allow-file-access-from-files",
                   "--no-pdf-header-footer", "--virtual-time-budget=8000", "--user-data-dir=" + tmp,
                   "--print-to-pdf=" + str(pdf), page.as_uri()]
        printed = subprocess.run(command, capture_output=True, timeout=90)
        if printed.returncode or not pdf.exists():
            raise RuntimeError(printed.stderr.decode(errors="replace")[-1200:])
        with pymupdf.open(pdf) as doc:
            if len(doc) != 1 or not doc[0].get_text().strip():
                raise ValueError("Expected a single vector figure with live labels")
            doc[0].get_pixmap(matrix=pymupdf.Matrix(3,3)).save(target.with_suffix(".png"))
        shutil.copyfile(pdf,target)
        print("Wrote",target.name)
