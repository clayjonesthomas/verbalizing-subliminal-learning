# /// script
# dependencies = ["pymupdf"]
# ///
"""Run with uv run verify.py INPUT.docx OUTPUT_DIRECTORY after compilation."""

import re
import sys
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pymupdf

source, out = map(Path, sys.argv[1:])
with ZipFile(source) as z:
    doc = ET.fromstring(z.read("word/document.xml"))
    paragraphs, numbered = [], []
    section = 0
    for p in doc.iterfind(".//{*}p"):
        text = "".join(
            t.text or " " for t in p.iter() if t.tag.endswith(("}t", "}br"))
        ).strip()
        if not text:
            continue
        style = p.find("./{*}pPr/{*}pStyle")
        kind = next(iter(style.attrib.values())) if style is not None else ""
        prefix = ""
        if (
            kind == "Heading5"
            and text.rstrip(":") == "Abstract (required field in the SPAR report)"
        ):
            text = "Abstract"
        if kind == "Heading3":
            section += 1
            prefix = str(section)
            text = text.removeprefix("[Clay] ").removeprefix("[Hari] ")
            if text == "Conclusions":
                text = "Conclusion"
        paragraphs.append(text)
        numbered.append(prefix + text)
    words = " ".join(paragraphs).split()
    original = " ".join(numbered)
    urls = [
        r.get("Target")
        for r in ET.fromstring(z.read("word/_rels/document.xml.rels"))
        if r.get("Type").endswith("/hyperlink")
    ]
    media = sorted(
        z.read(name) for name in z.namelist() if name.startswith("word/media/")
    )
assert media == sorted(p.read_bytes() for p in (out / "figures").glob("*.png"))
tex = (out / "main.tex").read_text()
assert sorted(urls) == sorted(re.findall(r"\\href\{([^}]+)\}", tex))
# Strip only the markup emitted by convert.py, preserving word boundaries.
body = tex.split(r"\begin{document}")[1].split(r"\end{document}")[0]
body = re.sub(r"\\(?:href|paperfigure|begin|end)\{[^}]*\}", "", body)
body = body.replace(r"\textquoteright{}", "’")
body = re.sub(
    r"\\(?:papertitle|abstractheading|section|textit|textbf|textsuperscript|hl|item)",
    "",
    body,
)
body = re.sub(r"\\([%&_#$])", r"\1", body).replace("{", "").replace("}", "")
assert words == body.split(), "TeX word sequence differs"
print(len(words), "whitespace-delimited tokens match")
pdf = pymupdf.open(out / "main.pdf")
assert set(urls) == {l["uri"] for p in pdf for l in p.get_links()}
assert len(media) == sum(len(p.get_images()) for p in pdf)
parts = []
for page in pdf:
    lines = page.get_text().strip().splitlines()
    assert lines.pop() == str(page.number + 1)
    parts.extend(re.sub(r"^[•–] ", "", line) for line in lines)
rendered = unicodedata.normalize("NFC", "\n".join(parts))
rendered = (
    rendered.replace("ﬀ", "ff")
    .replace("ﬃ", "ffi")
    .replace("ﬁ", "fi")
    .replace("ﬂ", "fl")
)
# Compare all non-layout characters in order. Allow only added end-of-line hyphens.
expected = re.sub(r"\s", "", original)
i = 0
for pos, char in enumerate(rendered):
    if char.isspace():
        continue
    if rendered.startswith("-\n", pos) and expected[i : i + 1] != "-":
        continue
    if expected[i : i + 1] != char:
        raise ValueError((expected[i - 24 : i + 35], rendered[pos - 24 : pos + 35]))
    i += 1
assert i == len(expected)
print(i, "non-space characters match,", len(urls), "links,", len(media), "figures")
