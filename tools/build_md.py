#!/usr/bin/env python3
"""Regenerate the Markdown twin (blog-*.md) of every blog post from its HTML.

Run from the repo root after editing a post: python3 tools/build_md.py
Needs pandoc on PATH. The HTML page is the source; never edit the .md by hand.
"""
import glob
import html
import re
import subprocess
import sys

SITE = "https://brunose.github.io"


def text(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def first(pattern, source, default=""):
    m = re.search(pattern, source, re.S)
    return m.group(1) if m else default


def absolutize(fragment):
    # Site-relative links become absolute; links between posts point at the Markdown twins.
    fragment = re.sub(r'href="/(blog-[a-z0-9-]+)\.html(#[^"]*)?"', rf'href="{SITE}/\1.md"', fragment)
    return re.sub(r'(href|src)="/', rf'\1="{SITE}/', fragment)


def to_markdown(fragment):
    # Mermaid diagrams and plain code become fenced blocks; figures become an image plus an italic caption.
    fragment = re.sub(r'<div class="mermaid">(.*?)</div>',
                      lambda m: '<pre><code class="language-mermaid">'
                      + "\n".join(line.strip() for line in m.group(1).strip().splitlines()) + "</code></pre>",
                      fragment, flags=re.S)
    fragment = re.sub(r"<figure>\s*(.*?)\s*<figcaption>(.*?)</figcaption>\s*</figure>",
                      r"<p>\1</p><p><em>\2</em></p>", fragment, flags=re.S)
    fragment = fragment.replace("<pre><code>", '<pre><code class="language-text">')  # fenced, not indented
    fragment = re.sub(r'\s(?:target|rel|loading|width|height)="[^"]*"', "", fragment)
    out = subprocess.run(["pandoc", "-f", "html", "-t", "gfm-raw_html", "--wrap=none"],
                         input=absolutize(fragment), capture_output=True, text=True, check=True)
    return out.stdout.strip()


def build(path):
    page = open(path, encoding="utf-8").read()
    hero = first(r'<div class="post-hero">(.*?)<hr class="rule">', page)
    body = first(r'<article class="prose">(.*?)</article>', page)
    if not hero or not body:
        sys.exit(f"{path}: post-hero or article not found")
    tags = [text(t) for t in re.findall(r'<span class="post-tag">(.*?)</span>', hero, re.S)]
    notes = re.findall(r"<blockquote>.*?</blockquote>", hero, re.S)
    lines = [
        "# " + text(first(r'<h1 class="post-title">(.*?)</h1>', hero)),
        "",
        text(first(r'<p class="post-subtitle">(.*?)</p>', hero)),
        "",
        "- Published: " + text(first(r'<span class="post-date">(.*?)</span>', hero)),
        "- Author: Bruno Stefoni",
        "- Tags: " + ", ".join(tags),
        f"- HTML version: {SITE}/{path}",
        "",
    ]
    for note in notes:
        lines += [to_markdown(note), ""]
    lines += ["---", "", to_markdown(body), ""]
    out = path[:-5] + ".md"
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    return out


if __name__ == "__main__":
    for post in sorted(glob.glob("blog-*.html")):
        print(build(post))
