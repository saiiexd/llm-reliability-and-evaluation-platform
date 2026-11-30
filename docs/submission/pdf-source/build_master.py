"""Build the master explainer (one PDF for answering on every part).

Usage: python build_master.py <docs/team dir> <out.html>
Takes "Numbers to remember" and "Questions you may get" from each part guide,
adds a simple diagram and a short spoken explanation per part.
"""
import html
import re
import sys
from pathlib import Path

TEAM = Path(sys.argv[1])
OUT = Path(sys.argv[2])


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)


def section(md: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}[^\n]*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else ""


def md_list(block: str) -> str:
    """Numbered or bulleted list (with indented continuation lines) or a table."""
    lines = block.splitlines()
    if lines and lines[0].startswith("|"):
        rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines if l.startswith("|")]
        rows = [r for r in rows if not set("".join(r)) <= set("-: ")]
        return ("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
                + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
                + "</table>") + md_list("\n".join(l for l in lines if not l.startswith("|")).strip())
    items: list[str] = []
    for l in lines:
        m = re.match(r"^(\d+\.|-) (.*)", l)
        if m:
            items.append(m.group(2))
        elif l.strip() and items:
            items[-1] += " " + l.strip()
    return "<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>" if items else ""


def qa(block: str) -> str:
    out = []
    for item in re.split(r"\n(?=\d+\. )", block.strip()):
        item = " ".join(s.strip() for s in item.splitlines())
        m = re.match(r"^\d+\. \*\*(.+?)\*\*\s*(.*)", item)
        if m:
            out.append(f'<div class="q"><div class="qq">Q. {inline(m.group(1))}</div><div class="qa">{inline(m.group(2))}</div></div>')
    return "".join(out)


def flow(steps: list[tuple[str, str]], highlight: int | None = None) -> str:
    """Simple left-to-right boxes with arrows."""
    n = len(steps)
    w, gap = (680 - 24 * (n - 1)) / n, 24
    parts = []
    for i, (t, s) in enumerate(steps):
        x = i * (w + gap)
        fill, stroke = ("#e8eefc", "#2f5bd3") if highlight is None or i == highlight else ("#f4f5f7", "#c9ced6")
        parts.append(f'<rect x="{x:.1f}" y="4" width="{w:.1f}" height="64" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
                     f'<text x="{x + w / 2:.1f}" y="31" text-anchor="middle" font-size="12.5" font-weight="700">{html.escape(t)}</text>'
                     f'<text x="{x + w / 2:.1f}" y="50" text-anchor="middle" font-size="10.5" fill="#5b6270">{html.escape(s)}</text>')
        if i < n - 1:
            ax = x + w + 3
            parts.append(f'<path d="M{ax:.1f} 36 h{gap - 9}" stroke="#2f5bd3" stroke-width="2" marker-end="url(#ar)"/>')
    return f'<svg viewBox="0 0 680 72">{"".join(parts)}</svg>'


def stack(rows: list[tuple[str, str]]) -> str:
    """Simple top-to-bottom boxes with arrows."""
    parts, y = [], 4
    for i, (t, s) in enumerate(rows):
        parts.append(f'<rect x="140" y="{y}" width="400" height="48" rx="10" fill="#e8eefc" stroke="#2f5bd3" stroke-width="1.5"/>'
                     f'<text x="340" y="{y + 21}" text-anchor="middle" font-size="12.5" font-weight="700">{html.escape(t)}</text>'
                     f'<text x="340" y="{y + 38}" text-anchor="middle" font-size="10.5" fill="#5b6270">{html.escape(s)}</text>')
        if i < len(rows) - 1:
            parts.append(f'<path d="M340 {y + 50} v14" stroke="#2f5bd3" stroke-width="2" marker-end="url(#ar)"/>')
        y += 68
    return f'<svg viewBox="0 0 680 {y}">{"".join(parts)}</svg>'


def bars(rows: list[tuple[str, float, str, bool]], maxv: float) -> str:
    """Horizontal bars: (label, value, value text, highlighted)."""
    parts = ['<line x1="200" y1="0" x2="200" y2="%d" stroke="#16181d"/>' % (len(rows) * 30)]
    for i, (lab, v, txt, hi) in enumerate(rows):
        y = i * 30
        bw = 380 * v / maxv
        parts.append(f'<text x="0" y="{y + 19}" font-size="11.5">{html.escape(lab)}</text>'
                     f'<rect x="200" y="{y + 5}" width="{bw:.1f}" height="19" rx="4" fill="{"#2f5bd3" if hi else "#aab1bc"}"/>'
                     f'<text x="{206 + bw:.1f}" y="{y + 19}" font-size="11.5" font-weight="700">{html.escape(txt)}</text>')
    return f'<svg viewBox="0 0 680 {len(rows) * 30 + 4}">{"".join(parts)}</svg>'


PARTS = [
    ("part-1-architecture.md", "Part 1", "Sai Venkat", "How the system is built",
     "The whole system has three layers: the website, the API, and the backend that does the work.",
     stack([("Website (console)", "React · what people click · port 5173"),
            ("API", "FastAPI · carries requests and results · port 8000"),
            ("Backend", "Python · runs experiments, talks to AI, grades, saves"),
            ("AI models + saved files", "Ollama on the laptop GPU · one file per run")]),
     "Our project has three layers, like a restaurant. The website is the dining room where people see results. "
     "The API is the waiter that carries requests. The backend is the kitchen: it runs every question, talks to the AI "
     "model, grades the answers and saves everything. One command, python run.py, starts it all. Every run is saved with "
     "all its evidence and a fingerprint of its settings, so results can be checked and repeated."),
    ("part-2-evaluation.md", "Part 2", "Anushka Jain", "How answers are checked",
     "Four checkers mark every answer, from strict to lenient, and we test whether the AI checker can be trusted.",
     flow([("AI's answer", '"in 1947"'), ("Exact match", "wrong (strict)"), ("SQuAD match", "wrong, F1 0.67"),
           ("AI judge", "right (meaning)"), ("Result", "checkers disagree")]),
     "We never trust one checker. Exact match wants the exact words, SQuAD match ignores small words and punctuation, "
     "and an AI judge reads for meaning. A second AI judge checks that the answer comes from the pages the AI read. "
     "On the same answers they gave 30%, 43% and 58%, so grading changes the result. In EXP-003 we re-graded saved "
     "answers: the judge was consistent, and rubric v2 fixed a bug where 'I don't know' was marked as supported. "
     "The project also detects 'I don't know' answers and shows them on the Start here page."),
    ("part-3-retrieval.md", "Part 3", "Venu Yadav", "How the search finds the right page",
     "Before answering, the system searches the text and gives the AI the 3 most relevant pieces.",
     flow([("Paragraphs", "Wikipedia (SQuAD)"), ("Cut into chunks", "378 pieces"), ("Turn into numbers", "embeddings"),
           ("Find closest", "top 3 chunks"), ("Give to the AI", "in the prompt")]),
     "RAG means search first, then answer, like an open-book exam. We cut the Wikipedia paragraphs into 378 chunks, turn "
     "each into numbers called embeddings, and find the 3 chunks closest in meaning to the question. Because we know which "
     "chunk each question came from, we can check the search on its own: it found the right chunk in its top 3 for 87% of "
     "questions. With the pages, correct answers rose from 13% to 58%."),
    ("part-4-models.md", "Part 4", "Harshavardhan", "The AI models",
     "Two small AI models run free on our own laptop, so every run can be repeated.",
     bars([("Qwen 4B, from memory", 13.3, "13% correct", False), ("Qwen 4B, 3 pages", 58.3, "58% correct", True),
           ("Gemma 1B, from memory", 6.7, "7% correct", False), ("Gemma 1B, 3 pages", 50, "50% correct", True)], 70),
     "We used two models, Qwen 3 with 4 billion parameters and Gemma 3 with 1 billion, running on our laptop GPU with "
     "Ollama, so there is no API cost and we control every setting. With temperature 0, 57 of 60 answers were the same "
     "when run again. Giving the model pages to read made it much more accurate but slower: about 350 milliseconds "
     "instead of 119, because the prompt grows from about 65 to 500 tokens. Qwen looked better than Gemma, but with "
     "60 questions that is not proven."),
    ("part-5-frontend.md", "Part 5", "Archie Bakshi", "The website (console)",
     "A website that shows every run and every answer in plain words.",
     flow([("Start here", "home page"), ("Pick a run", "dropdown"), ("See the score", "e.g. 18 of 60"),
           ("Open a question", "answer + why"), ("Researcher view", "all details")]),
     "The console is a React website. The Start here page shows a real run: how many answers every checker accepted, "
     "one square per question, and for each question what the AI said, the right answer and why it went wrong. The "
     "researcher view has Overview, Experiments, Results and Analysis with comparisons and charts. A switch chooses real "
     "data or demo data, and demo runs are clearly marked Simulated."),
    ("part-6-diagnosis-robustness.md", "Part 6", "Akshit Gupta", "Why answers fail, and robustness",
     "The system names the step that failed, and we test how it reacts to small changes.",
     bars([("Nothing changed (noise)", 1.7, "1.7% flipped", False), ("Pages reversed", 5.0, "5.0%", True),
           ("Unrelated page added", 6.7, "6.7%", True), ("Question reworded", 19.3, "19.3%", True)], 25),
     "For every wrong answer the platform checks fixed rules in order: did it crash, do the checkers disagree, did the "
     "search miss the right page, or did it find the page and still answer wrongly. The first match is the cause. In "
     "EXP-002 we made small changes: reversing the pages changed only 5% of results, but rewording the question changed "
     "19%; for 42 of 57 reworded questions the search returned different pages. We use confidence intervals and the McNemar test to check whether a "
     "difference is real, and we wrote every hypothesis before running."),
]

GENERAL_QA = [
    ("What is your project in one line?", "A test lab that checks whether an AI's answers can be trusted, and when an answer is wrong, finds out which step failed."),
    ("What problem does it solve?", "Teams using AI with documents only know an answer is wrong, not why. We separate search problems, writing problems and grading problems."),
    ("What is RAG?", "Retrieval Augmented Generation: search for relevant text first, then let the AI answer using it."),
    ("What data did you use?", "60 questions from SQuAD v1.1 (Stanford questions on Wikipedia paragraphs) with known answers."),
    ("Which models?", "Qwen 3 4B and Gemma 3 1B, run locally with Ollama on an RTX 3050 laptop GPU. nomic-embed-text for search."),
    ("What is your main finding?", "The same answers scored 30%, 43% or 58% depending on the checker. So the grader must be checked too."),
    ("What did each experiment test?", "EXP-001: model and search reliability. EXP-002: robustness to small changes. EXP-003: whether the AI judge can be trusted."),
    ("What is new or different about your work?", "Every answer is graded by several independent checkers, every failure is linked to a pipeline step, and every result keeps its full evidence and can be repeated."),
    ("What are the limitations?", "Only 60 questions, so small differences cannot be proven. The AI judge is not yet compared with human grading; the labelling kit is ready."),
    ("What would you do next?", "Collect human labels to validate the judge, use more questions, and test more models."),
    ("How did you make sure results are honest?", "Hypotheses were committed before running, all raw runs are archived, demo data is marked Simulated, and failed hypotheses are reported."),
    ("How is it tested?", "659 automated tests: 576 backend (pytest) and 83 frontend (Vitest), plus ruff, mypy and ESLint checks."),
    ("Who did what?", "Answer truthfully, using CONTRIBUTIONS.md. The 6 parts in this guide are presentation roles."),
    ("Did you use AI tools?", "If you did, say yes, and explain how: you designed and directed the work, checked the results, and can explain every part."),
]

body = []
body.append("""
<section>
<div class="kicker">LLM Reliability &amp; Evaluation Platform</div>
<h1>The complete project, in the simplest words</h1>
<p class="lead">One guide to answer for every part. Each part has: one line, a simple picture, what to say, the numbers, and the questions with answers.</p>
<div class="box"><b>The project in one line:</b> a test lab that asks an AI questions with known answers, checks every answer with
several checkers, and when an answer is wrong, finds out which step went wrong.</div>
<h3>The story</h3>
<p>Think of an open-book exam. The student (the AI) gets a question, looks up pages in a book (<b>search</b>), and writes an answer.
A good teacher does not just say "wrong". The teacher asks: did the student open the wrong page, or read the right page and still
write a bad answer? And is my own marking fair? <b>Our project is that teacher, built as software.</b></p>
<h3>The five steps</h3>
""" + flow([("1 Question", "60 from SQuAD"), ("2 Search", "find 3 pages"), ("3 Answer", "local AI writes"),
            ("4 Check", "4 checkers mark"), ("5 Diagnose", "which step failed")]) + """
<h3>The three experiments and what we found</h3>
<table>
<tr><th>Experiment</th><th>Question we asked</th><th>Answer in simple words</th></tr>
<tr><td><b>EXP-001</b></td><td>How good are the AI and the search?</td><td>With pages to read, correct answers went from 13% to 58%. Search found the right page in its top 3 for 87% of questions.</td></tr>
<tr><td><b>EXP-002</b></td><td>Does it break with small changes?</td><td>Rewording a question changed 19% of results; shuffling the pages only 5%.</td></tr>
<tr><td><b>EXP-003</b></td><td>Can we trust the AI checker?</td><td>It is consistent (0 changes when re-grading). A new rubric fixed one bug but did not make it agree better with SQuAD scoring.</td></tr>
</table>
<h3>The main lesson</h3>
""" + bars([("Exact match", 30, "30%", False), ("SQuAD match", 43.3, "43%", False), ("AI judge", 58.3, "58%", True)], 70) + """
<p class="cap">The very same answers, three different scores. How you grade decides the number, so the grader must be checked too.</p>
<h3>Who explains which part</h3>
<table>
<tr><th>Part</th><th>Topic</th><th>Presenter</th></tr>
<tr><td>1</td><td>How the system is built</td><td>Sai Venkat</td></tr>
<tr><td>2</td><td>How answers are checked</td><td>Anushka Jain</td></tr>
<tr><td>3</td><td>How the search works</td><td>Venu Yadav</td></tr>
<tr><td>4</td><td>The AI models</td><td>Harshavardhan</td></tr>
<tr><td>5</td><td>The website and live demo</td><td>Archie Bakshi</td></tr>
<tr><td>6</td><td>Why answers fail, and robustness</td><td>Akshit Gupta</td></tr>
</table>
</section>
""")

for fname, num, who, title, oneline, svg, say in PARTS:
    md = (TEAM / fname).read_text()
    body.append(f"""
<section>
<div class="kicker">{num} · {html.escape(who)}</div>
<h2>{html.escape(title)}</h2>
<div class="box"><b>In one line:</b> {html.escape(oneline)}</div>
{svg}
<h3>Say this (about 1 minute)</h3>
<p class="say">{html.escape(say)}</p>
<h3>Numbers to remember</h3>
{md_list(section(md, "Numbers to remember"))}
<h3>Questions and answers</h3>
{qa(section(md, "Questions you may get"))}
</section>""")

body.append("<section><div class=\"kicker\">Whole project</div><h2>Questions about the whole project</h2>"
            + "".join(f'<div class="q"><div class="qq">Q. {html.escape(q)}</div><div class="qa">{html.escape(a)}</div></div>' for q, a in GENERAL_QA)
            + """<h3>If you do not know an answer</h3>
<ul><li>Say "I am not sure" and say where you would look. Never guess a number.</li>
<li>Give the one-line summary of that part from this guide, and say who owns it.</li></ul>
<h3>Words in one line each</h3>
<table>
<tr><td><b>LLM</b></td><td>An AI that reads and writes text.</td></tr>
<tr><td><b>Embedding</b></td><td>Text turned into numbers so similar meanings are close.</td></tr>
<tr><td><b>Chunk</b></td><td>A small piece of a document (up to 800 characters).</td></tr>
<tr><td><b>Top-K</b></td><td>The K best search results.</td></tr>
<tr><td><b>Hit@K</b></td><td>Was the right chunk in the top K? Yes or no.</td></tr>
<tr><td><b>MRR</b></td><td>How high the right chunk ranks (1, 1/2, 1/3...), averaged.</td></tr>
<tr><td><b>LLM judge</b></td><td>An AI used to grade another AI's answer.</td></tr>
<tr><td><b>Rubric</b></td><td>The grading instructions given to the judge.</td></tr>
<tr><td><b>Faithfulness</b></td><td>Is the answer supported by the pages the AI read?</td></tr>
<tr><td><b>Temperature</b></td><td>Randomness setting: 0 is most predictable.</td></tr>
<tr><td><b>Kappa (κ)</b></td><td>How much two checkers agree beyond chance.</td></tr>
<tr><td><b>p-value</b></td><td>Chance of a difference this big by luck alone; below 0.05 means probably real.</td></tr>
<tr><td><b>Fingerprint</b></td><td>A unique code of the settings; any change gives a new code.</td></tr>
</table></section>""")

OUT.write_text("""<!doctype html><html><head><meta charset="utf-8"><title>Complete Guide</title><style>
@page { size: A4; margin: 14mm 15mm 13mm; }
:root { --ink:#16181d; --muted:#5b6270; --blue:#2f5bd3; --blue-soft:#e8eefc; }
* { box-sizing:border-box; }
body { margin:0; font-family: Inter, "Noto Sans", "DejaVu Sans", sans-serif; color:var(--ink); font-size:10pt; line-height:1.48; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
section { break-before:page; } section:first-of-type { break-before:auto; }
.kicker { font-size:8pt; letter-spacing:.12em; text-transform:uppercase; color:var(--blue); font-weight:600; }
h1 { font-size:20pt; margin:2px 0 4px; } h2 { font-size:16pt; margin:2px 0 6px; }
h3 { font-size:10.5pt; margin:12px 0 4px; break-after:avoid; }
.lead { color:var(--muted); margin:0 0 8px; } p { margin:0 0 6px; }
.box { background:var(--blue-soft); border-left:3px solid var(--blue); padding:6px 10px; border-radius:0 6px 6px 0; margin:6px 0 10px; }
.say { background:#f4f5f7; border-radius:6px; padding:8px 10px; font-size:10.2pt; }
svg { display:block; width:100%; height:auto; margin:4px 0; } svg text { font-family: Inter, "Noto Sans", "DejaVu Sans", sans-serif; }
.cap { font-size:8.8pt; color:var(--muted); }
table { width:100%; border-collapse:collapse; font-size:9.3pt; margin:4px 0 8px; }
th { text-align:left; font-size:8.4pt; text-transform:uppercase; color:var(--muted); border-bottom:1.5px solid var(--ink); padding:3px 6px 3px 0; }
td { padding:4px 6px 4px 0; border-bottom:1px solid #e3e6eb; vertical-align:top; } tr { break-inside:avoid; }
ul { margin:0 0 6px; padding-left:18px; } li { margin-bottom:2px; }
code { font-family:"JetBrains Mono",monospace; font-size:8.6pt; background:#f1f3f6; padding:0 3px; border-radius:3px; }
.q { margin:0 0 6px; break-inside:avoid; } .qq { font-weight:700; } .qa { color:#2b2f36; padding-left:14px; }
</style></head><body>
<svg width="0" height="0" style="position:absolute"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2f5bd3"/></marker></defs></svg>
""" + "\n".join(body) + "</body></html>")
print("ok")
