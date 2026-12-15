#!/usr/bin/env python3
"""Static podcast station: RSS feed + episode pages + gradeable quizzes.

The station is a plain directory (a GitHub Pages repo) holding
station.yaml and episodes/<slug>/{episode.json, audio.mp3, ...}.
Optional `channels:` in station.yaml define themed sub-feeds at
<base_url><name>/feed.xml holding the episodes tagged with any of the
channel's tags; they reuse the station's episode pages and audio.
`hidden_tags:` keeps episodes with those tags out of the main feed and
index (e.g. an archive channel for superseded versions); their pages
and audio stay where they were.

  station.py add STATION_DIR DRAFT_DIR --slug SLUG [--date ISO] [--tag T]
  (optional: episode.json "figures": [{"src": "x.png", "caption": "..."}], files in the
  episode dir; shown on the episode page and inline in the feed notes)
  station.py build STATION_DIR

`add` copies a finished draft in (episode.mp3/.srt/.txt/.quiz.json and
episode.meta.json with title/summary/duration) and rebuilds. `build`
renders feed.xml, index.html, cover.png (plus a content-hashed copy the
feeds point at, so apps re-fetch changed art) and each episode page from the
episode.json records, so the site is always reproducible from data.
"""
import argparse
import hashlib
import html
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

import yaml

from quiz import ANSWER_SLOT, LEVELS, grading_prompt


def load_station(root):
    cfg = yaml.safe_load((root / "station.yaml").read_text())
    cfg["base_url"] = cfg["base_url"].rstrip("/") + "/"
    cfg["episodes_url"] = cfg["base_url"]  # channels keep the station's
    return cfg


def channel_config(cfg, name):
    """Station config for a channel: own title/feed/cover, shared episodes."""
    ch = cfg["channels"][name]
    return dict(cfg, **{k: v for k, v in ch.items() if k != "tags"},
                base_url=f'{cfg["base_url"]}{name}/', tags=set(ch["tags"]))


def load_episodes(root):
    eps = []
    for f in sorted((root / "episodes").glob("*/episode.json")):
        ep = json.loads(f.read_text())
        ep["dir"] = f.parent
        eps.append(ep)
    return sorted(eps, key=lambda e: e["date"], reverse=True)


def _hms(seconds):
    s = int(round(seconds))
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _ep_url(cfg, ep, name=""):
    return f'{cfg["episodes_url"]}episodes/{ep["slug"]}/{name}'


def show_notes(cfg, ep):
    """Plain-text notes; the quiz link is what the spoken outro points to."""
    lines = [ep["summary"].strip(), "",
             f"Comprehension quiz (graded, adapts easier/harder): "
             f"{_ep_url(cfg, ep)}#quiz"]
    if ep.get("sources"):
        lines += ["", "Sources:"] + [f"- {s}" for s in ep["sources"]]
    return "\n".join(lines)


def _linkify(escaped):
    return re.sub(r"(https?://[^\s<]+)", r'<a href="\1">\1</a>', escaped)


def render_feed(cfg, eps):
    it = "http://www.itunes.com/dtds/podcast-1.0.dtd"
    items = []
    for ep in eps:
        notes = show_notes(cfg, ep)
        notes_html = "<p>" + "</p><p>".join(
            _linkify(html.escape(p)).replace("\n", "<br>")
            for p in notes.split("\n\n")) + "</p>"
        notes_html += "".join(  # podcast apps show these inline in the episode notes
            f'<p><img src="{html.escape(_ep_url(cfg, ep, f["src"]))}" alt="{html.escape(f.get("caption", ""))}"><br>'
            f'{html.escape(f.get("caption", ""))}</p>' for f in ep.get("figures", []))
        date = datetime.fromisoformat(ep["date"])
        if "T" not in ep["date"]:  # plain date: publish at noon
            date = date.replace(hour=12)
        date = date.replace(tzinfo=date.tzinfo or timezone.utc)
        items.append(f"""  <item>
    <title>{escape(ep["title"])}</title>
    <guid isPermaLink="false">{escape(cfg["episodes_url"])}{escape(ep["slug"])}</guid>
    <link>{escape(_ep_url(cfg, ep))}</link>
    <pubDate>{format_datetime(date)}</pubDate>
    <description><![CDATA[{notes_html}]]></description>
    <itunes:summary>{escape(notes)}</itunes:summary>
    <itunes:duration>{_hms(ep["duration"])}</itunes:duration>
    <itunes:explicit>false</itunes:explicit>
    <enclosure url="{escape(_ep_url(cfg, ep, "audio.mp3"))}" length="{ep["bytes"]}" type="audio/mpeg"/>
    <podcast:transcript url="{escape(_ep_url(cfg, ep, "transcript.srt"))}" type="application/srt" language="en"/>
  </item>""")
    built = format_datetime(datetime.now(timezone.utc))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="{it}" xmlns:podcast="https://podcastindex.org/namespace/1.0" xmlns:atom="http://www.w3.org/2005/Atom">
<channel>
  <title>{escape(cfg["title"])}</title>
  <link>{escape(cfg["base_url"])}</link>
  <atom:link href="{escape(cfg["base_url"])}feed.xml" rel="self" type="application/rss+xml"/>
  <description>{escape(cfg["description"])}</description>
  <language>en-us</language>
  <lastBuildDate>{built}</lastBuildDate>
  <itunes:author>{escape(cfg["author"])}</itunes:author>
  <itunes:summary>{escape(cfg["description"])}</itunes:summary>
  <itunes:image href="{escape(cfg["base_url"])}{cfg["cover"]}"/>
  <image><url>{escape(cfg["base_url"])}{cfg["cover"]}</url><title>{escape(cfg["title"])}</title><link>{escape(cfg["base_url"])}</link></image>
  <itunes:category text="Technology"/>
  <itunes:explicit>false</itunes:explicit>
  <itunes:type>episodic</itunes:type>
{chr(10).join(items)}
</channel>
</rss>
"""


def render_cover(cfg, path):
    """Simple typographic 1400px cover (apps require a square image)."""
    from PIL import Image, ImageDraw, ImageFont
    size = 1400
    img = Image.new("RGB", (size, size), (20, 24, 33))
    d = ImageDraw.Draw(img)

    def font(px):
        for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
            try:
                return ImageFont.truetype(name, px)
            except OSError:
                continue
        return ImageFont.load_default(px)

    # A ladder motif: three rising steps (foundation -> core -> stretch).
    for i, shade in enumerate([(52, 120, 246), (89, 154, 255), (147, 192, 255)]):
        x0 = 170 + i * 240
        d.rectangle([x0, 820 - i * 100, x0 + 210, 980], fill=shade)
    words = cfg["title"].split()
    d.text((170, 230), " ".join(words[:2]), font=font(150), fill=(240, 243, 248))
    if len(words) > 2:
        d.text((170, 400), " ".join(words[2:]), font=font(150), fill=(240, 243, 248))
    small, line, y = font(56), "", 1090
    for word in cfg.get("tagline", "").split() + [None]:
        trial = f"{line} {word}".strip() if word else line
        if word and d.textlength(trial, font=small) <= size - 340:
            line = trial
            continue
        d.text((170, y), line, font=small, fill=(170, 180, 196))
        line, y = word or "", y + 72
    img.save(path)


CSS = """
:root{--bg:#f7f7f5;--fg:#1b1d22;--muted:#5d6470;--card:#fff;--line:#e3e4e8;
--accent:#2f6fe4;--accent-fg:#fff;--good:#1d7a46;--bad:#b3261e;--soft:#eef3fd}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121419;
--fg:#e8eaee;--muted:#9aa3b2;--card:#1b1e25;--line:#2c313b;--accent:#6ea2ff;
--accent-fg:#0d1118;--good:#5cc98a;--bad:#ff8a80;--soft:#1e2738}}
:root[data-theme=dark]{--bg:#121419;--fg:#e8eaee;--muted:#9aa3b2;--card:#1b1e25;
--line:#2c313b;--accent:#6ea2ff;--accent-fg:#0d1118;--good:#5cc98a;--bad:#ff8a80;--soft:#1e2738}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.55 system-ui,
-apple-system,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 16px 80px}
a{color:var(--accent)}
h1{font-size:1.9rem;line-height:1.2;margin:.2em 0 .4em}
h2{font-size:1.25rem;margin:2em 0 .6em}
.muted{color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:18px 18px 16px;margin:14px 0}
audio{width:100%;margin:10px 0}
code{background:var(--soft);padding:2px 6px;border-radius:6px;word-break:break-all}
button{font:inherit;font-size:.92rem;border:1px solid var(--line);background:var(--card);
color:var(--fg);border-radius:8px;padding:7px 12px;cursor:pointer}
button.primary{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
button:disabled{opacity:.45;cursor:default}
.row{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
textarea{width:100%;min-height:96px;font:inherit;padding:10px;border-radius:8px;
border:1px solid var(--line);background:var(--bg);color:var(--fg)}
.levels{display:flex;gap:6px;margin:8px 0 10px}
.level{font-size:.8rem;padding:3px 10px;border-radius:999px;border:1px solid var(--line);
color:var(--muted)}
.level.on{background:var(--soft);color:var(--fg);border-color:var(--accent)}
.idea{font-weight:600}
.q{font-size:1.08rem;margin:6px 0 10px}
.check label{display:flex;gap:8px;align-items:flex-start;margin:6px 0}
.score{font-weight:600;margin-top:8px}
.hidden{display:none}
.choice{display:block;width:100%;text-align:left;margin:6px 0;padding:10px 12px}
.choice.right{border-color:var(--good);color:var(--good);font-weight:600}
.choice.wrong{border-color:var(--bad);color:var(--bad)}
.mcfb{margin-top:8px}
.ep h3{margin:.1em 0 .2em;font-size:1.15rem}
"""

QUIZ_JS = r"""
const QUIZ = JSON.parse(document.getElementById('quiz-data').textContent);
const LEVELS = ['foundation','core','stretch'];
const LABEL = {foundation:'Easier', core:'Core', stretch:'Harder'};
const root = document.getElementById('quiz-root');
QUIZ.ideas.forEach((idea, i) => {
  let level = 'core';
  const card = document.createElement('div'); card.className = 'card';
  card.innerHTML = `<div class="idea">${i+1}. ${esc(idea.idea)}</div>
    <div class="levels">${LEVELS.map(l=>`<span class="level" data-l="${l}">${LABEL[l]}</span>`).join('')}</div>
    <div class="q"></div>
    <div class="mc"></div>
    <div class="open">
    <textarea placeholder="Your answer, in your own words"></textarea>
    <div class="row">
      <button class="primary" data-a="claude">Grade with Claude</button>
      <button data-a="chatgpt">Grade with ChatGPT</button>
      <button data-a="copy">Copy grading prompt</button>
      <button data-a="self">Check myself</button>
    </div>
    </div>
    <div class="row">
      <button data-a="down">&larr; Easier question</button>
      <button data-a="up">Harder question &rarr;</button>
      <button data-a="hint">Hint</button>
    </div>
    <div class="hintbox muted hidden"></div>
    <div class="check hidden"></div>`;
  root.appendChild(card);
  const ta = card.querySelector('textarea');
  const q = () => idea.ladder.find(x => x.level === level);
  function show() {
    card.querySelectorAll('.level').forEach(s => s.classList.toggle('on', s.dataset.l === level));
    card.querySelector('.q').textContent = q().question;
    card.querySelector('[data-a=down]').disabled = level === 'foundation';
    card.querySelector('[data-a=up]').disabled = level === 'stretch';
    ta.value = ''; card.querySelector('.check').classList.add('hidden');
    card.querySelector('.hintbox').classList.add('hidden');
    const x = q(), mc = card.querySelector('.mc');
    card.querySelector('.open').classList.toggle('hidden', !!x.choices);
    mc.innerHTML = x.choices ? x.choices.map((c, k) =>
      `<button class="choice" data-c="${k}">${'ABCDE'[k]}. ${esc(c)}</button>`).join('') +
      '<div class="mcfb"></div>' : '';
  }
  function choose(btn) {
    const x = q(), k = +btn.dataset.c, right = k === x.answer;
    btn.classList.add(right ? 'right' : 'wrong');
    if (right) card.querySelectorAll('.choice').forEach(b => b.disabled = b !== btn);
    const fb = ((x.choice_feedback || [])[k] || '').replace(/^(correct|incorrect|right|wrong|not quite)\b[.:!]?\s*/i, '');
    card.querySelector('.mcfb').innerHTML = `<b>${right ? 'Right.' : 'Not quite.'}</b> ${esc(fb)} ` +
      (right ? (level === 'stretch' ? '' : '<span class="muted">Now try the harder question.</span>')
             : '<span class="muted">Try another option, or tap Hint.</span>');
  }
  function prompt() {
    const a = ta.value.trim() || '(no answer yet: ask me this question, then grade my reply)';
    return QUIZ.prompts[i][level].split(QUIZ.slot).join(a);
  }
  card.addEventListener('click', ev => {
    const c = ev.target.closest('[data-c]'); if (c) return choose(c);
    const a = ev.target.dataset && ev.target.dataset.a; if (!a) return;
    if (a === 'down' || a === 'up') {
      level = LEVELS[LEVELS.indexOf(level) + (a === 'up' ? 1 : -1)]; show();
    } else if (a === 'claude') {
      window.open('https://claude.ai/new?q=' + encodeURIComponent(prompt()), '_blank');
    } else if (a === 'chatgpt') {
      window.open('https://chatgpt.com/?q=' + encodeURIComponent(prompt()), '_blank');
    } else if (a === 'copy') {
      navigator.clipboard.writeText(prompt()).then(() => { ev.target.textContent = 'Copied'; });
    } else if (a === 'hint') {
      const h = card.querySelector('.hintbox'); h.textContent = q().hint || ''; h.classList.remove('hidden');
    } else if (a === 'self') {
      const box = card.querySelector('.check');
      box.innerHTML = '<div class="muted">Tick what your answer covered:</div>' +
        q().key_points.map((p,k) => `<label><input type="checkbox" data-k="${k}"> ${esc(p)}</label>`).join('') +
        `<div class="score"></div><p><b>Reference answer.</b> ${esc(q().reference_answer)}</p>` +
        ((q().misconceptions||[]).length ? '<p class="muted"><b>Common mistakes:</b> ' +
          q().misconceptions.map(esc).join(' &middot; ') + '</p>' : '');
      box.classList.remove('hidden');
      const upd = () => {
        const n = box.querySelectorAll('input:checked').length, t = q().key_points.length;
        const next = n / t >= 0.67 ? (level === 'stretch' ? 'You have this idea.' : 'Try the harder question.')
                                   : (level === 'foundation' ? 'Re-listen to this part, then retry.' : 'Try the easier question first.');
        box.querySelector('.score').textContent = `${n} of ${t} key points. ${next}`;
      };
      box.addEventListener('change', upd); upd();
    }
  });
  show();
});
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
"""


def _page(title, body, description=""):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description)}">
<style>{CSS}</style></head>
<body><main>{body}</main></body></html>
"""


def render_episode_page(cfg, ep):
    quiz = ep.get("quiz")
    notes = html.escape(ep["summary"]).replace("\n\n", "</p><p>")
    figures = "".join(
        f'<figure><a href="{html.escape(f["src"])}"><img src="{html.escape(f["src"])}" '
        f'alt="{html.escape(f.get("caption", ""))}" style="max-width:100%;height:auto"></a>'
        f'<figcaption class="muted">{html.escape(f.get("caption", ""))}</figcaption></figure>'
        for f in ep.get("figures", []))
    sources = "".join(f'<li><a href="{html.escape(s)}">{html.escape(s)}</a></li>'
                      for s in ep.get("sources", []))
    body = f"""<p><a href="../../">&larr; {html.escape(cfg["title"])}</a></p>
<h1>{html.escape(ep["title"])}</h1>
<p class="muted">{ep["date"][:10]} &middot; {round(ep["duration"] / 60)} min</p>
<audio controls preload="none" src="audio.mp3"></audio>
<p>{notes}</p>
{figures}
{f"<h2>Sources</h2><ul>{sources}</ul>" if sources else ""}
<p class="muted"><a href="transcript.txt">Transcript</a></p>"""
    if quiz:
        data = dict(quiz, slot=ANSWER_SLOT, prompts=[
            {lvl: grading_prompt(dict(quiz, episode_title=ep["title"]), i, lvl)
             for lvl in LEVELS} for i in range(len(quiz["ideas"]))])
        blob = json.dumps(data).replace("</", "<\\/")
        body += f"""
<h2 id="quiz">Comprehension quiz</h2>
<p class="muted">Each idea has three questions: easier, core, and harder.
Easier questions are multiple choice and check instantly. For the others,
answer in your own words, then grade with an AI tutor that has the answer key
(it adapts: an easier question if you miss, a harder one if you nail it),
or check yourself against the key points.</p>
<div id="quiz-root"></div>
<script type="application/json" id="quiz-data">{blob}</script>
<script>{QUIZ_JS}</script>"""
    return _page(ep["title"], body, ep["summary"][:200])


def render_index(cfg, eps, channels=()):
    feed = cfg["base_url"] + "feed.xml"
    up = "" if cfg["base_url"] == cfg["episodes_url"] else "../"
    items = "".join(f"""<div class="card ep"><h3><a href="{up}episodes/{e["slug"]}/">{html.escape(e["title"])}</a></h3>
<div class="muted">{e["date"][:10]} &middot; {round(e["duration"] / 60)} min{" &middot; quiz" if e.get("quiz") else ""}</div>
<audio controls preload="none" src="{up}episodes/{e["slug"]}/audio.mp3"></audio></div>""" for e in eps)
    chans = "".join(f'<li><a href="{n}/">{html.escape(c["title"])}</a>: '
                    f'{html.escape(c.get("tagline", ""))}</li>' for n, c in channels)
    body = (f'<p><a href="../">&larr; {html.escape(cfg["station_title"])}</a></p>'
            if up else "") + f"""<h1>{html.escape(cfg["title"])}</h1>
<p>{html.escape(cfg["description"])}</p>
<div class="card"><b>Subscribe.</b> In Podcast Addict: <i>+</i> &rarr; <i>RSS feed</i>,
then paste <code>{html.escape(feed)}</code>
<div class="row"><button onclick="navigator.clipboard.writeText('{feed}');this.textContent='Copied'">Copy feed URL</button></div></div>
{f"<h2>Channels</h2><ul>{chans}</ul>" if chans else ""}
<h2>Episodes</h2>{items or '<p class="muted">No episodes yet.</p>'}"""
    return _page(cfg["title"], body, cfg["description"])


def versioned_cover(out):
    """Copy out/cover.png to out/cover-<hash>.png and return that name.

    Podcast apps cache artwork by URL, so a changed cover only reaches them
    under a new URL. Older versioned copies are removed."""
    data = (out / "cover.png").read_bytes()
    name = f"cover-{hashlib.sha256(data).hexdigest()[:10]}.png"
    for old in out.glob("cover-*.png"):
        if old.name != name:
            old.unlink()
    if not (out / name).exists():
        (out / name).write_bytes(data)
    return name


def build(root):
    cfg = load_station(root)
    eps = load_episodes(root)
    for ep in eps:
        qf = ep["dir"] / "quiz.json"
        ep["quiz"] = json.loads(qf.read_text()) if qf.exists() else None
        (ep["dir"] / "index.html").write_text(render_episode_page(cfg, ep))
    if not (root / "cover.png").exists():
        render_cover(cfg, root / "cover.png")
    hidden = set(cfg.get("hidden_tags", []))
    main = [e for e in eps if not hidden & set(e.get("tags", []))]
    (root / "feed.xml").write_text(render_feed(dict(cfg, cover=versioned_cover(root)), main))
    channels = list(cfg.get("channels", {}).items())
    (root / "index.html").write_text(render_index(cfg, main, channels))
    (root / ".nojekyll").write_text("")
    for name, _ in channels:
        ch = channel_config(dict(cfg, station_title=cfg["title"]), name)
        ch_eps = [e for e in eps if ch["tags"] & set(e.get("tags", []))]
        out = root / name
        out.mkdir(exist_ok=True)
        if not (out / "cover.png").exists():
            render_cover(ch, out / "cover.png")
        (out / "feed.xml").write_text(render_feed(dict(ch, cover=versioned_cover(out)), ch_eps))
        (out / "index.html").write_text(render_index(ch, ch_eps))
        print(f"[Station] channel {name}: {len(ch_eps)} episode(s)",
              file=sys.stderr)
    print(f"[Station] built {len(eps)} episode(s) -> {root}", file=sys.stderr)


def add(root, draft, slug, date=None, sources=(), tags=()):
    meta = json.loads((draft / "episode.meta.json").read_text())
    dest = root / "episodes" / slug
    dest.mkdir(parents=True, exist_ok=True)
    for src, name in (("episode.mp3", "audio.mp3"), ("episode.srt", "transcript.srt"),
                      ("episode.txt", "transcript.txt"), ("episode.quiz.json", "quiz.json")):
        if (draft / src).exists():
            shutil.copy2(draft / src, dest / name)
    record = {"slug": slug, "title": meta["title"], "summary": meta["summary"],
              "date": date or datetime.now().date().isoformat(),
              "duration": meta["duration"],
              "bytes": (dest / "audio.mp3").stat().st_size,
              "sources": list(sources), "tags": list(tags)}
    (dest / "episode.json").write_text(json.dumps(record, indent=1))
    build(root)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("station", type=Path)
    a.add_argument("draft", type=Path)
    a.add_argument("--slug", required=True)
    a.add_argument("--date", help="YYYY-MM-DD or full ISO timestamp")
    a.add_argument("--tag", action="append", default=[],
                   help="channel tag (repeatable); see channels in station.yaml")
    a.add_argument("--sources-file", type=Path,
                   help="one source URL per line, listed in the show notes")
    b = sub.add_parser("build")
    b.add_argument("station", type=Path)
    args = ap.parse_args()
    if args.cmd == "add":
        sources = ([u.strip() for u in args.sources_file.read_text().splitlines()
                    if u.strip()] if args.sources_file else [])
        add(args.station, args.draft, args.slug, args.date, sources, args.tag)
    else:
        build(args.station)


if __name__ == "__main__":
    main()
