"""Self-contained HTML reports (images embedded as base64), adapted from an earlier POD report builder.
Light and dark themes; tables; one section per pipeline step."""
import base64
import datetime
import html
from pathlib import Path

CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#666;--line:#ddd;--acc:#2e6db4;--warn:#b5651d}
@media (prefers-color-scheme:dark){:root{--bg:#16171a;--fg:#e8e8ea;--mut:#a0a0a8;--line:#333;--acc:#7fb0ff;--warn:#f0a35e}}
body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;max-width:1100px;margin:auto;padding:16px}
h1{font-size:1.6em} h2{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:2em} .mut{color:var(--mut)}
figure{margin:1em 0} img{max-width:100%;height:auto;border:1px solid var(--line)} figcaption{color:var(--mut);font-size:.9em}
table{border-collapse:collapse;width:100%;font-size:.9em} th,td{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
.tw{overflow-x:auto} .warn{color:var(--warn);font-weight:600} code{font-size:.9em}
"""


class Report:
    def __init__(self, title, subtitle=""):
        self.title, self.subtitle, self.parts, self.nfig = title, subtitle, [], 0

    def h(self, text, level=2):
        self.parts.append(f"<h{level}>{html.escape(text)}</h{level}>")

    def p(self, text, raw=False):
        self.parts.append(f"<p>{text if raw else html.escape(text)}</p>")

    def bullets(self, items, raw=False):
        self.parts.append("<ul>" + "".join(f"<li>{i if raw else html.escape(str(i))}</li>" for i in items) + "</ul>")

    def table(self, head, rows):
        h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
        r = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        self.parts.append(f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{r}</tbody></table></div>')

    def fig(self, path, caption):
        path = Path(path)
        if not path.exists():
            self.p(f"[missing figure: {path.name}]"); return
        self.nfig += 1
        b = base64.b64encode(path.read_bytes()).decode()
        self.parts.append(f'<figure><img loading="lazy" src="data:image/png;base64,{b}" alt="Figure {self.nfig}">'
                          f'<figcaption><b>Figure {self.nfig}.</b> {html.escape(caption)} '
                          f'<span class="mut">({html.escape(path.name)})</span></figcaption></figure>')

    def write(self, out):
        body = "\n".join(self.parts)
        doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
               f"<title>{html.escape(self.title)}</title><style>{CSS}</style></head><body>"
               f"<h1>{html.escape(self.title)}</h1><p class='mut'>{html.escape(self.subtitle)} — generated "
               f"{datetime.date.today().isoformat()}</p>{body}</body></html>")
        Path(out).write_text(doc)
        return out
