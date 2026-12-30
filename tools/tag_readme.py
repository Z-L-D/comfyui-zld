"""Put release badges on README.md from docs/node_tags.json.

    python tools/tag_readme.py            # rewrite README.md in place
    python tools/tag_readme.py --check    # exit 1 if README.md is out of date

Badges:
  version       the node's own version (docs/node_tags.json `version`),
                with a collapsible update history when the node has one.
  NEW           the node first shipped in the current pack version
                (pyproject.toml `version` == the node's `added`), or after
                `new_since` in docs/node_tags.json, when that is set (use it
                when several pack versions go out in one release).
  ZLD original  the node is a ZLD method, designed here rather than
                ported from a paper or another repo. Permanent.

Badges go on their own line under each node heading (the heading text, and
so its #anchor, never changes) and after the node's link in the Contents
index. Everything the script writes sits between <!--zld-tags--> and
<!--/zld-tags--> markers and is stripped and rewritten on every run, so the
script is safe to rerun.

When a node changes: bump its `version` in docs/node_tags.json and add a
history entry {version, date, change}; rerun this script.

For a release: add every new node to docs/node_tags.json with
"added": "<new version>", bump `version` in pyproject.toml, run this script.
Last release's NEW badges drop off by themselves.
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
TAGS = os.path.join(ROOT, "docs", "node_tags.json")
PYPROJECT = os.path.join(ROOT, "pyproject.toml")

OPEN, CLOSE = "<!--zld-tags-->", "<!--/zld-tags-->"
STYLE = "?style=flat-square"
ORIG_BADGE = f"![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4{STYLE})"


def version_badge(v):
    return f"![node v{v}](https://img.shields.io/badge/node%20version-{v.replace('-', '--')}-57606a{STYLE})"


def _vkey(v):
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-]", v))


def is_new(added, version, since=None):
    """New in this release; with `new_since` in node_tags.json, everything added after that release."""
    return added == version if not since else added != "0.x" and _vkey(since) < _vkey(added) <= _vkey(version)


def _html(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", s)


def _when(h):
    """'pack 1.1.0, 2026-12-16' (pack = the pack release that first ships the change)."""
    return h.get("date", "")


def added_text(added):
    """Plain sentence naming the pack release that first shipped the section's node(s)."""
    v = sorted(a for a in added if a != "0.x")
    if not v:
        return "Added before pack 1.0.0."
    if "0.x" in added or len(v) > 1:
        return f"Added before pack 1.0.0; newest node here added in pack {v[-1]}."
    return f"Added in pack {v[0]}."


def history_html(sec, names):
    """<details> block listing every history entry of the section's nodes, newest first."""
    rows = []
    multi = len(sec["keys"]) > 1
    for key in sec["keys"]:
        for h in sec["hist"].get(key, []):
            who = f"{names.get(key, key)} " if multi else ""
            rows.append((h.get("date", ""), _vkey(h["version"]),
                         f"<li><b>{who}{h['version']}</b> ({_when(h)}): {_html(h['change'])}</li>"))
    if not rows:
        return ""
    rows.sort(reverse=True)
    return "<details><summary>Update history</summary><ul>" + "".join(r[2] for r in rows) + "</ul></details>"


def new_badge(version, short=False):
    if short:
        return f"![NEW](https://img.shields.io/badge/NEW-2ea043{STYLE})"
    v = version.replace("-", "--")
    return f"![NEW in {version}](https://img.shields.io/badge/NEW-{v}-2ea043{STYLE})"


def md_to_img(badges_md):
    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img alt="\1" src="\2">', badges_md)


def pack_version():
    m = re.search(r'^version\s*=\s*"([^"]+)"', open(PYPROJECT, encoding="utf-8").read(), re.M)
    if not m:
        sys.exit("tag_readme: no version in pyproject.toml")
    return m.group(1)


def slug(heading):
    """GitHub's heading anchor."""
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def strip(text):
    text = re.sub(r"\n\n" + re.escape(OPEN) + r".*?" + re.escape(CLOSE) + r"(?=\n)", "", text, flags=re.S)
    return re.sub(r" ?" + re.escape(OPEN) + r".*?" + re.escape(CLOSE), "", text, flags=re.S)


def legend(version):
    # HTML, not Markdown: the line starts with a comment, so GitHub treats it as an HTML block.
    return (f"{OPEN}<b>Tags:</b> {md_to_img(new_badge(version, short=True))} = new in {version} (this release). "
            f"{md_to_img(ORIG_BADGE)} = a ZLD method, designed for this pack rather than ported from a paper "
            f"or another repository; every other node implements the paper or code it cites.{CLOSE}")


def build(text, tags, version, names=None):
    names = names or {}
    had_legend = "<b>Tags:</b>" in text  # the legend is optional: keep it only if the README has one
    sections = {}
    for key, t in tags["nodes"].items():
        s = sections.setdefault(t["section"], {"new": False, "original": False, "keys": [], "version": "1.0.0",
                                               "hist": {}})
        s["new"] |= is_new(t.get("added", "0.x"), version, tags.get("new_since"))
        s.setdefault("added", set()).add(t.get("added", "0.x"))
        s["original"] |= bool(t.get("original"))
        s["keys"].append(key)
        v = t.get("version", "1.0.0")
        if _vkey(v) > _vkey(s["version"]):
            s["version"] = v
        if t.get("history"):
            s["hist"][key] = t["history"]

    def badges(sec, short):
        b = []
        if sec["new"]:
            b.append(new_badge(version, True))
        if sec["original"]:
            b.append(ORIG_BADGE)
        if not short:
            b.append(version_badge(sec["version"]))
        return " ".join(b)

    text = strip(text)
    lines = text.split("\n")
    found, by_anchor = set(), {}
    out = []
    for line in lines:
        out.append(line)
        m = re.match(r"(#{2,4}) (.+)$", line)
        if m and m.group(2).strip() in sections:
            h = m.group(2).strip()
            found.add(h)
            by_anchor[slug(h)] = sections[h]
            b = badges(sections[h], short=False)
            if b:
                # A line that starts with an HTML comment is an HTML block on
                # GitHub, so Markdown image syntax there shows as raw text.
                # Use <img> tags on these lines.
                out.append("")
                out.append(f"{OPEN}{md_to_img(b)}{history_html(sections[h], names)}{CLOSE}")
    # "Added in pack X." at the end of the first body paragraph under each tagged heading.
    i, cur = 0, None
    while i < len(out):
        m = re.match(r"(#{2,4}) (.+)$", out[i])
        if m:
            cur = m.group(2).strip() if m.group(2).strip() in sections else None
        elif cur and out[i].startswith(("|", "#")):
            # no description paragraph before the table: give the sentence its own paragraph
            out[i:i] = [f"{OPEN}{added_text(sections[cur]['added'])}{CLOSE}", ""]
            cur = None
            i += 2
        elif cur and out[i].strip() and not out[i].startswith((OPEN, "|", "<", "!", "#", "-", "```", "**Example workflow:**")):
            j = i
            while j + 1 < len(out) and out[j + 1].strip() and not out[j + 1].startswith(("|", "#", "<")):
                j += 1
            out[j] = out[j].rstrip() + f" {OPEN}{added_text(sections[cur]['added'])}{CLOSE}"
            cur = None
            i = j
        i += 1
    missing = sorted(set(sections) - found)
    if missing:
        sys.exit("tag_readme: headings in node_tags.json not found in README.md:\n  " + "\n  ".join(missing))
    text = "\n".join(out)

    # Contents index: badge after each link to a tagged section.
    start = text.index("## Contents")
    end = text.index("\n---", start)
    toc = text[start:end]
    linked = set()

    def tag_link(m):
        a = m.group(2)
        if a in by_anchor:
            linked.add(a)
            b = badges(by_anchor[a], short=True)
            if b:
                return f"{m.group(0)} {OPEN}{b}{CLOSE}"
        return m.group(0)

    toc = re.sub(r"\[([^\]]+)\]\(#([^)]+)\)", tag_link, toc)
    text = text[:start] + toc + text[end:]
    unlinked = sorted(set(by_anchor) - linked)

    # Legend after the diagram key paragraph.
    if had_legend:
        i = text.index("**Diagram key:**")
        j = text.index("\n", i)
        text = text[:j] + "\n\n" + legend(version) + text[j:]
    return text, unlinked


def main():
    tags = json.load(open(TAGS, encoding="utf-8"))
    version = pack_version()
    old = open(README, encoding="utf-8").read()
    names = {}
    try:  # display names, for history entries of sections that document several nodes
        src = open(os.path.join(ROOT, "node.py"), encoding="utf-8").read()
        i = src.rfind("NODE_DISPLAY_NAME_MAPPINGS")
        names = dict(re.findall(r'"(\w+)":\s*"([^"]+)"', src[i:]))
    except Exception:
        pass
    new, unlinked = build(old, tags, version, names)
    if unlinked:
        print("tag_readme: sections not linked from Contents: " + ", ".join(unlinked))
    if "--check" in sys.argv:
        if new != old:
            sys.exit("tag_readme: README.md badges are out of date; run tools/tag_readme.py")
        print("tag_readme: README.md up to date")
        return
    open(README, "w", encoding="utf-8").write(new)
    n_new = sum(is_new(t.get("added", "0.x"), version, tags.get("new_since")) for t in tags["nodes"].values())
    n_orig = sum(bool(t.get("original")) for t in tags["nodes"].values())
    print(f"tag_readme: version {version}, {n_new} new nodes, {n_orig} ZLD originals")


if __name__ == "__main__":
    main()
