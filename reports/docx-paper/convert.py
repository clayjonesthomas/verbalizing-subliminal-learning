"""Convert the collaborative Word export to a single-column XeLaTeX project."""

import argparse
import json
import re
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
HERE = Path(__file__).resolve().parent


def value(parent, name):
    node = parent.find(".//" + W + name)
    return node.get(W + "val") if node is not None else None


def plain(node):
    return "".join(x.text or "" for x in node.iter(W + "t"))


def escape(text):
    special = {c: "\\" + c for c in "#$%&_{}"}
    special.update(
        {
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
            "\\": r"\textbackslash{}",
        }
    )
    return "".join(special.get(c, c) for c in text)


def inline(node, links, *, upright=False):
    if node.tag == W + "t":
        return escape(node.text or "")
    if node.tag == W + "br":
        return "\n"
    if node.tag == W + "tab":
        return " "
    text = "".join(inline(child, links, upright=upright) for child in node)
    if not text.strip():
        return text
    if node.tag == W + "hyperlink":
        url = links[node.get(R + "id")]
        if not re.fullmatch(r"https?://[\w./:?=&%#~+-]+", url):
            raise ValueError(f"Check link {url}")
        return r"\href{" + url + "}{" + text + "}"
    if node.tag == W + "r":
        for tag, macro in (
            ("b", "textbf"),
            ("i", "textit"),
            ("vertAlign", "textsuperscript"),
            ("highlight", "hl"),
        ):
            if upright and tag == "i":
                continue
            if value(node, tag) in ("1", "true", "superscript", "yellow"):
                if macro == "hl":
                    text = text.replace("’", r"\textquoteright{}")
                text = text.replace(
                    text.strip(), "\\" + macro + "{" + text.strip() + "}"
                )
    return text


def comments(doc, archive):
    if "word/comments.xml" not in archive.namelist():
        return []
    active, selections = set(), {}
    for node in doc.iter():
        key = node.get(W + "id")
        if node.tag == W + "commentRangeStart":
            active.add(key)
            selections[key] = ""
        elif node.tag == W + "commentRangeEnd":
            active.discard(key)
        elif node.tag == W + "t":
            for k in active:
                selections[k] += node.text or ""
    return [
        dict(
            id=c.get(W + "id"),
            author=c.get(W + "author"),
            selection=selections.get(c.get(W + "id"), ""),
            comment="\n".join(map(plain, c.iter(W + "p"))),
        )
        for c in ET.fromstring(archive.read("word/comments.xml"))
    ]


def convert(archive, out):
    doc = ET.fromstring(archive.read("word/document.xml"))
    links = {
        r.get("Id"): r.get("Target")
        for r in ET.fromstring(archive.read("word/_rels/document.xml.rels"))
    }
    if any(
        doc.find(".//" + W + tag) is not None
        for tag in ("tbl", "ins", "del", "footnoteReference")
    ):
        raise ValueError("Review tables, tracked changes or notes before conversion")
    lines = [r"\documentclass{article}", r"\input{layout}", r"\begin{document}"]
    depth, pending, figures = 0, None, {}
    for p in doc.find(W + "body").findall(W + "p"):
        text = inline(p, links).strip()
        images = p.findall(".//{*}blip")
        if not text and not images:
            continue
        level = value(p, "ilvl")
        target = int(level) + 1 if level else 0
        while depth > target:
            lines.append(r"\end{itemize}")
            depth -= 1
        while depth < target:
            lines.append(r"\begin{itemize}")
            depth += 1
        if images:
            if text or pending or len(images) != 1:
                raise ValueError("Expected a standalone figure followed by its caption")
            path = links[images[0].get(R + "embed")]
            if not path.endswith(".png"):
                raise ValueError(path)
            pending = f"figures/figure-{len(figures) + 1}.png"
            figures[pending] = archive.read("word/" + path)
        elif pending:
            caption = inline(p, links, upright=True).strip().partition("\n")[0]
            rest = text.partition("\n")[2]
            if not plain(p).startswith("Figure "):
                raise ValueError("Missing figure caption")
            lines.append(r"\paperfigure{" + pending + "}{" + caption.strip() + "}")
            if rest.strip():
                lines.append(rest.strip())
            pending = None
        elif depth:
            lines.append(r"\item " + text)
        elif value(p, "pStyle") == "Heading1":
            lines.append(r"\papertitle{" + text + "}")
        elif value(p, "pStyle") == "Heading5":
            text = re.sub(
                r"^Abstract \(required field in the SPAR report\):?$", "Abstract", text
            )
            lines.extend([r"\abstractheading{" + text + "}", r"\begin{quote}"])
        elif value(p, "pStyle") == "Heading3":
            if lines.count(r"\begin{quote}") > lines.count(r"\end{quote}"):
                lines.append(r"\end{quote}")
            text = re.sub(r"^\[(?:Clay|Hari)\]\s*", "", text)
            if text == "Conclusions":
                text = "Conclusion"
            lines.append(r"\section{" + text + "}")
        else:
            lines.append(text.replace("\n", "\n\n"))
    if pending:
        raise ValueError("Uncaptioned figure")
    lines.extend([r"\end{itemize}"] * depth + [r"\end{document}"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name, data in figures.items():
        (out / name).write_bytes(data)
    for name in ("layout.tex", "arxiv.sty", "License.txt"):
        if out.resolve() != HERE:
            shutil.copyfile(HERE / name, out / name)
    (out / "main.tex").write_text("\n\n".join(lines) + "\n", encoding="utf8")
    notes = comments(doc, archive)
    (out.parent / (out.name + "-comments.json")).write_text(
        json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(len(figures), "figures,", len(notes), "comments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.docx) as source:
        convert(source, args.output)
