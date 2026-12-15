# Word export to single-column paper

Run these commands from this directory. Choose a fresh destination for each
revision to preserve any edits made directly to the previous LaTeX project.

```sh
input="$HOME/Downloads/merged blog post.docx"
out="$HOME/code/SALVE-paper-next"
python3 convert.py "$input" "$out"
(cd "$out" && tectonic main.tex)
uv run verify.py "$input" "$out"
```

Python 3.10+ uses only the standard library for conversion. Verification uses
PyMuPDF via uv. Tectonic 0.17.0 was used for the build. Alternatively, upload
the generated project to Overleaf and select XeLaTeX with main.tex as the
root document. Keep layout.tex, arxiv.sty, License.txt and figures together.
The sibling file ending in -comments.json contains private Word review notes,
authors and selected text. Keep it separate when sharing the paper.

This converter targets the formatting of this Google Docs export. Heading 1
is the title, Heading 5 labels the abstract and Heading 3 marks sections.
Lists are bulleted. Each PNG precedes a caption starting with Figure.
A line break inside the caption separates subsequent prose. Blank paragraphs
are spacing. The script does not attempt general Word layout conversion.
Check new formatting features before relying on them. Verification compares
the word sequence with TeX, non-space characters with PDF text, hyperlink
targets and PNG bytes. PDF comparison ignores page numbers, list markers,
line-wrap hyphens and typographic ligatures.

The unmodified [arxiv style by George Kour](https://github.com/kourgeorge/arxiv-style)
is included under the MIT license. The layout omits automatic preprint text,
running titles, and author/date fields. Sections are numbered. The converter shortens the
SPAR abstract label to Abstract, removes leading [Clay] and [Hari] tags
from section headings and changes Conclusions to Conclusion.
