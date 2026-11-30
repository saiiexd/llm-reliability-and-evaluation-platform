"""Render docs/team/*.md into one printable HTML file (small Markdown subset)."""
import html
import re
import sys
from pathlib import Path

team = Path(sys.argv[1])
out = Path(sys.argv[2])
order = ["README.md"] + sorted(p.name for p in team.glob("part-*.md"))


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    return t


def convert(md: str) -> str:
    lines = md.splitlines()
    o, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            buf = []
            while not lines[j].startswith("```"):
                buf.append(lines[j]); j += 1
            o.append("<pre>" + html.escape("\n".join(buf)) + "</pre>"); i = j + 1; continue
        m = re.match(r"^(#{1,3}) (.*)", ln)
        if m:
            lvl = len(m.group(1)); o.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>"); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip("|").split("|")]); i += 1
            head, body = rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
            o.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                     + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                     + "</table>"); continue
        m = re.match(r"^(\d+\.|-) (.*)", ln)
        if m:
            tag = "ol" if m.group(1)[0].isdigit() else "ul"
            items = []
            while i < len(lines) and (re.match(r"^(\d+\.|-) ", lines[i]) or (lines[i].startswith("   ") and items)):
                mm = re.match(r"^(\d+\.|-) (.*)", lines[i])
                if mm:
                    items.append(mm.group(2))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            o.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>"); continue
        if not ln.strip():
            i += 1; continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||```|\d+\. |- )", lines[i]):
            buf.append(lines[i].strip()); i += 1
        o.append("<p>" + inline(" ".join(buf)) + "</p>")
    return "\n".join(o)


parts = []
for n, name in enumerate(order):
    cls = ' class="pb"' if n else ""
    parts.append(f"<section{cls}>" + convert((team / name).read_text()) + "</section>")

out.write_text("""<!doctype html><html><head><meta charset="utf-8"><title>Team Guide</title><style>
@page { size: A4; margin: 15mm 16mm 14mm; }
body { font-family: Inter, "Noto Sans", "DejaVu Sans", sans-serif; color:#16181d; font-size:10pt; line-height:1.5; }
h1 { font-size:18pt; margin:0 0 8px; padding-bottom:4px; border-bottom:2px solid #16181d; }
h2 { font-size:12pt; color:#2f5bd3; margin:14px 0 4px; break-after:avoid; }
h3 { font-size:10.5pt; margin:10px 0 3px; break-after:avoid; }
p { margin:0 0 6px; } ul, ol { margin:0 0 6px; padding-left:20px; } li { margin-bottom:2px; }
table { width:100%; border-collapse:collapse; font-size:9.2pt; margin:4px 0 8px; }
th { text-align:left; font-size:8.4pt; text-transform:uppercase; color:#5b6270; border-bottom:1.5px solid #16181d; padding:3px 6px 3px 0; }
td { padding:4px 6px 4px 0; border-bottom:1px solid #e3e6eb; vertical-align:top; } tr { break-inside:avoid; }
code { font-family:"JetBrains Mono",monospace; font-size:8.6pt; background:#f1f3f6; padding:0 3px; border-radius:3px; }
pre { font-family:"JetBrains Mono",monospace; font-size:8.6pt; background:#f1f3f6; padding:6px 8px; border-radius:5px; white-space:pre-wrap; }
.pb { break-before:page; }
</style></head><body>""" + "\n".join(parts) + "</body></html>")
print("ok", len(order), "sections")
