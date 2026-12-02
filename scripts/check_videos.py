#!/usr/bin/env python3
"""Daily video health checker for spicydrama.stream.

Scope: the Popular tab's first 5 pages (the top 100 titles by live view
counts — the videos people actually watch). The whole catalog can be checked
with --all, but that outgrew the Actions job limit as the site grew.

Ranking mirrors the site's Popular tab exactly:
  1. live view counts from Firebase /views.json (one REST GET, no token)
  2. fallback: the views.json seed file in the repo
  3. fallback: rating order (same as a cold site)

Probes each episode URL the same way the site resolves them:
  - streamable.com/<id>      -> api.streamable.com/videos/<id> (JSON, files.mp4)
  - direct .mp4 (any host)   -> ranged GET (Range: bytes=0-0)
  - any other page URL       -> plain GET
Statuses: ALIVE / DEAD (404/410) / BLOCKED (403/429 etc. -> likely anti-bot or
rate limit, needs a human look) / TIMEOUT.

Writes health-report.html (self-contained, replaced on every run) and prints
a one-line summary for the workflow commit message.
"""
import argparse
import html
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

SITE = "https://spicydrama.stream"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
TIMEOUT = 12
SLEEP = 0.35          # politeness between requests
RETRY_TRANSIENT = 1   # extra attempt for 5xx/timeout/429
PAGE = "videos.html"  # checker lives in repo; report links to the live site

DB_URL = "https://viewsspicydrama-default-rtdb.asia-southeast1.firebasedatabase.app"
ITEMS_PER_PAGE = 20   # same as index.html
DEFAULT_PAGES = 5     # Popular pages 1-5 = top 100 titles
VIEWS_SEED = "views.json"  # repo seed the site itself falls back to


def http_get(url, headers=None, data=None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})}, data=data)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.status, r.read()


def probe(url):
    """Return (status, detail) for one episode URL."""
    m = re.match(r"(?:https?://)?(?:www\.)?streamable\.com/([\w]+)", url)
    if m:
        vid = m.group(1)
        api = f"https://api.streamable.com/videos/{vid}"
        try:
            code, body = http_get(api, headers={"Accept": "application/json"})
            data = json.loads(body.decode("utf-8", "replace"))
            mp4 = ((data.get("files") or {}).get("mp4")) or {}
            if mp4.get("url"):
                return ("ALIVE" if mp4.get("status", 2) == 2 else "ALIVE"), "streamable file ready"
            if data.get("status") == 1:
                return "BLOCKED", "streamable: still processing"
            return "DEAD", f"streamable: no mp4 (HTTP {code})"
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return "DEAD", f"streamable HTTP {e.code}"
            return ("BLOCKED", f"streamable HTTP {e.code}") if e.code in (403, 429) else ("TIMEOUT", f"HTTP {e.code}")
        except Exception as e:
            return "TIMEOUT", f"streamable: {type(e).__name__}"

    if re.search(r"\.mp4($|\?)", url):
        try:
            code, _ = http_get(url, headers={"Range": "bytes=0-0", "Accept": "*/*"})
            return "ALIVE", f"HTTP {code}"
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return "DEAD", f"HTTP {e.code}"
            if e.code in (403, 429):
                return "BLOCKED", f"HTTP {e.code} (anti-bot/rate limit?)"
            return "TIMEOUT", f"HTTP {e.code}"
        except Exception as e:
            return "TIMEOUT", type(e).__name__

    # generic page URL (dailymotion etc.) — exists vs gone
    try:
        code, _ = http_get(url)
        return "ALIVE", f"page HTTP {code}"
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return "DEAD", f"page HTTP {e.code}"
        return "BLOCKED", f"page HTTP {e.code}"
    except Exception as e:
        return "TIMEOUT", type(e).__name__


def probe_with_retry(url):
    result = probe(url)
    if result[0] in ("TIMEOUT", "BLOCKED") and RETRY_TRANSIENT:
        time.sleep(1.5)
        result = probe(url)
    return result


def collapse(nums):
    """[2,3,4,7] -> '2-4, 7'"""
    if not nums:
        return ""
    runs, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        runs.append((start, prev))
        start = prev = n
    runs.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def popular_scope(cat, pages):
    """The titles the site's Popular tab shows on its first `pages` pages,
    ranked exactly like the site ranks them (see module docstring)."""
    counts = {}
    source = "rating fallback (no view counts)"
    try:
        req = urllib.request.Request(DB_URL + "/views.json", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            counts = json.loads(r.read().decode("utf-8")) or {}
        if isinstance(counts, dict) and counts:
            source = "Firebase live views"
    except Exception as e:
        print(f"[scope] Firebase views fetch failed ({type(e).__name__}: {e})", flush=True)
    if not (isinstance(counts, dict) and counts):
        try:
            with open(VIEWS_SEED, encoding="utf-8") as f:
                counts = json.load(f) or {}
            if counts:
                source = "views.json seed"
        except Exception:
            counts = {}
    ranked = sorted(cat, key=lambda r: counts.get(r["slug"]) or 0, reverse=True)
    take = min(pages * ITEMS_PER_PAGE, len(cat))
    print(f"[scope] Popular pages 1-{pages}: top {take} of {len(cat)} titles by views (source: {source})", flush=True)
    return ranked[:take]


def main():
    ap = argparse.ArgumentParser(description="Probe episode URLs for the health report")
    ap.add_argument("catalog", nargs="?", default="videos.json")
    ap.add_argument("--all", action="store_true",
                    help="check the whole catalog instead of Popular pages 1-5 (slow — outgrew the Actions job limit)")
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES,
                    help=f"how many Popular pages to check (default {DEFAULT_PAGES})")
    args = ap.parse_args()

    cat = json.load(open(args.catalog, encoding="utf-8"))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    scoped = cat if args.all else popular_scope(cat, args.pages)
    scope_note = "whole catalog" if args.all else f"Popular pages 1-{args.pages} (top {len(scoped)} by views)"

    results = []  # (rec, [(ep, url, status, detail)])
    totals = {"ALIVE": 0, "DEAD": 0, "BLOCKED": 0, "TIMEOUT": 0}
    for idx, rec in enumerate(scoped):
        eps = []
        for i, url in enumerate(rec.get("urls", []), 1):
            st, detail = probe_with_retry(url)
            totals[st] = totals.get(st, 0) + 1
            eps.append((i, url, st, detail))
            print(f"[{idx+1}/{len(scoped)}] {rec['slug']} ep{i}: {st} ({detail})", flush=True)
            time.sleep(SLEEP)
        results.append((rec, eps))

    def bad(ep_list):
        return [i for i, _, st, _ in ep_list if st in ("DEAD", "BLOCKED", "TIMEOUT")]

    rows = []
    for rec, eps in results:
        dead = [i for i, _, st, _ in eps if st == "DEAD"]
        blocked = [i for i, _, st, _ in eps if st in ("BLOCKED", "TIMEOUT")]
        alive = len(eps) - len(dead) - len(blocked)
        if dead:
            badge, cls = f"❌ {len(dead)} dead", "bad"
        elif blocked:
            badge, cls = f"⚠️ {len(blocked)} blocked", "warn"
        else:
            badge, cls = "✅ all good", "ok"
        detail = []
        if dead:
            detail.append(f"<span class='tag dead'>dead: eps {collapse(dead)}</span>")
        if blocked:
            detail.append(f"<span class='tag warn'>blocked: eps {collapse(blocked)}</span>")
        rows.append(f"""
      <tr class="{cls}">
        <td><a href="{SITE}/{PAGE}?slug={html.escape(rec['slug'])}" target="_blank">{html.escape(rec['title'])}</a></td>
        <td class="num">{len(eps)}</td>
        <td class="num">{alive}</td>
        <td>{badge}</td>
        <td>{' '.join(detail) or '<span class="tag ok">all {0} episodes playing</span>'.format(len(eps))}</td>
      </tr>""")

    # titles with problems first
    order = {"bad": 0, "warn": 1, "ok": 2}
    rows.sort(key=lambda r: order[re.search(r'class="(bad|warn|ok)"', r).group(1)])

    report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Video Health Report — {now}</title>
<style>
  :root {{ --bg: #0d0d0f; --card: #17171a; --line: #2a2a2e; --ok: #22c55e; --bad: #ef4444; --warn: #f59e0b; --txt: #e8e8ea; --dim: #9a9aa0; }}
  body {{ margin: 0; background: var(--bg); color: var(--txt); font: 15px/1.5 -apple-system, 'Segoe UI', Roboto, sans-serif; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 1.5rem 1rem 3rem; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 .3rem; }}
  .meta {{ color: var(--dim); font-size: .9rem; margin-bottom: 1.2rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .8rem; margin-bottom: 1.5rem; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1rem; }}
  .card b {{ font-size: 1.6rem; display: block; }}
  .card span {{ color: var(--dim); font-size: .85rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }}
  th, td {{ text-align: left; padding: .7rem .9rem; border-top: 1px solid var(--line); vertical-align: top; }}
  th {{ background: #202024; font-size: .85rem; color: var(--dim); text-transform: uppercase; letter-spacing: .04em; border-top: none; }}
  td a {{ color: var(--txt); font-weight: 600; text-decoration: none; }}
  td a:hover {{ color: #ffc94d; }}
  td.num {{ white-space: nowrap; }}
  tr.bad {{ box-shadow: inset 3px 0 0 var(--bad); }}
  tr.warn {{ box-shadow: inset 3px 0 0 var(--warn); }}
  .tag {{ display: inline-block; padding: .15rem .55rem; border-radius: 20px; font-size: .82rem; margin: .15rem .3rem .15rem 0; }}
  .tag.dead {{ background: rgba(239,68,68,.15); color: var(--bad); }}
  .tag.warn {{ background: rgba(245,158,11,.15); color: var(--warn); }}
  .tag.ok {{ background: rgba(34,197,94,.15); color: var(--ok); }}
  .foot {{ color: var(--dim); font-size: .85rem; margin-top: 1.2rem; }}
  @media (max-width: 640px) {{ th, td {{ padding: .55rem .6rem; }} h1 {{ font-size: 1.2rem; }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🎬 Video Health Report</h1>
  <div class="meta">Generated {now} · source: videos.json · scope: {scope_note} · <a style="color:#9a9aa0" href="{SITE}">{SITE}</a></div>
  <div class="cards">
    <div class="card"><b>{totals['ALIVE']}</b><span>episodes alive</span></div>
    <div class="card"><b style="color:var(--bad)">{totals['DEAD']}</b><span>dead (404 — video gone)</span></div>
    <div class="card"><b style="color:var(--warn)">{totals['BLOCKED']}</b><span>blocked (403/429 — check by hand)</span></div>
    <div class="card"><b style="color:var(--warn)">{totals['TIMEOUT']}</b><span>timed out / unclear</span></div>
    <div class="card"><b>{sum(1 for _, eps in results if not bad(eps))}/{len(results)}</b><span>titles fully OK</span></div>
  </div>
  <div class="table-wrap">
  <table>
    <tr><th>Title</th><th>Eps</th><th>Playing</th><th>Status</th><th>Details</th></tr>
    {''.join(rows)}
  </table>
  </div>
  <div class="foot">DEAD = host returns 404/410 (video deleted or expired — needs re-upload). BLOCKED = host refused the check (403/429 anti-bot or rate limit) — the video may still play in the browser. TIMEOUT = no answer in {TIMEOUT}s. Blocked/timeout episodes are re-probed once before being reported. This file is overwritten on every daily run.</div>
</div>
</body>
</html>"""

    with open("health-report.html", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n=== SUMMARY {now} ===")
    print(f"scope: {scope_note}")
    print(f"titles: {len(results)} | episodes: {sum(totals.values())}")
    print(f"ALIVE={totals['ALIVE']} DEAD={totals['DEAD']} BLOCKED={totals['BLOCKED']} TIMEOUT={totals['TIMEOUT']}")
    broken = [(rec['title'], bad(eps)) for rec, eps in results if bad(eps)]
    for title, eps in broken:
        print(f"BROKEN: {title} -> eps {collapse(eps)}")


if __name__ == "__main__":
    main()
