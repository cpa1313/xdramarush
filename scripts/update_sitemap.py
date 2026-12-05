#!/usr/bin/env python3
"""Regenerate sitemap.xml from the current videos.json catalog.

Runs in the daily video-health workflow (after the probe step) so the sitemap
always covers every record in the catalog — it used to silently go stale as
videos.json grew. Includes:
  - the homepage (daily, 1.0)
  - one videos.html?slug=... page per catalog record (weekly, 0.9)
  - dmca.html (monthly, 0.3)
health-report.html is intentionally excluded: it carries <meta robots noindex>
and is internal tooling, not something search engines should index.
"""
import json
import os
import urllib.parse
from datetime import date

SITE = "https://spicydrama.stream"
TODAY = date.today().isoformat()

with open("videos.json", encoding="utf-8") as f:
    cat = json.load(f)
slugs = [r["slug"] for r in cat]
assert len(slugs) == len(set(slugs)), "duplicate slugs in catalog"

urls = [(f"{SITE}/", "daily", "1.0")]
urls += [(f"{SITE}/videos.html?slug={urllib.parse.quote(s)}", "weekly", "0.9") for s in slugs]
urls += [(f"{SITE}/dmca.html", "monthly", "0.3")]

parts = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
for loc, freq, pri in urls:
    parts += ["  <url>",
              f"    <loc>{loc}</loc>",
              f"    <lastmod>{TODAY}</lastmod>",
              f"    <changefreq>{freq}</changefreq>",
              f"    <priority>{pri}</priority>",
              "  </url>"]
parts.append("</urlset>")

with open("sitemap.xml", "w", encoding="utf-8") as f:
    f.write("\n".join(parts) + "\n")
print(f"sitemap.xml: {len(urls)} urls (1 home + {len(slugs)} videos + 1 dmca), lastmod {TODAY}")
