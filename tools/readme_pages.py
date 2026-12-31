"""The node reference is one text split over several files, because GitHub stops rendering a README after 500 KiB.

README.md holds the introduction, the Contents index and the short sections; every `## category` of nodes lives in
docs/nodes/<category>.md. The other tools work on the joined text (every link is a plain `#anchor`):

    text = readme_pages.load()        # README.md with the category pages put back in place
    readme_pages.save(text)           # split again, links pointed at the right file

Run it alone to split a README.md that has been written as one piece, to refresh the links, and to point the notes in
example_workflows/ at the right page. `--check` only reports dead links, files that are too long, and what is out of date.
"""
import collections
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(ROOT, "README.md")
PAGES = os.path.join(ROOT, "docs", "nodes")
LIMIT = 450_000                                   # bytes; GitHub cuts at 512,000
RULE = "\n---------------------\n\n"
KEEP = {"Contents", "LTX Cinema Workflows", "Run logs (external interface)", "Papers Referenced"}    # stay in README.md
BACK = "[All nodes](../../README.md#contents)"
REPO = "https://github.com/Z-L-D/comfyui-zld"
TAGS = re.compile(r"<!--zld-tags-->.*?<!--/zld-tags-->", re.S)


def slug(heading):
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return s.replace(" ", "-")


def page_name(category):
    return re.sub(r"-+", "-", slug(category)) + ".md"


def _anchors(text):
    """GitHub's anchors of a file; a repeated heading gets -1, -2, ..."""
    seen, out = collections.Counter(), set()
    for h in re.findall(r"(?m)^#{1,6} (.+)$", text):
        a = slug(TAGS.sub("", h))
        out.add(a if not seen[a] else f"{a}-{seen[a]}")
        seen[a] += 1
    return out


def load():
    """The whole reference as one text."""
    text = open(README, encoding="utf-8").read()
    text = re.sub(r"\]\(docs/nodes/[\w-]+\.md#", "](#", text)
    parts = re.split(r"(?m)^<!--page:([\w-]+\.md)-->\n", text)
    out = parts[0]
    for name, rest in zip(parts[1::2], parts[2::2]):
        p = open(os.path.join(PAGES, name), encoding="utf-8").read()
        p = re.sub(r"\A# (.+)\n\n" + re.escape(BACK) + r"\n", r"## \1\n", p)
        p = re.sub(r"\]\((?:\.\./\.\./README\.md|[\w-]+\.md)#", "](#", p)
        p = p.replace('src="../', 'src="docs/').replace("](../../", "](")
        out += p + RULE + rest
    return out


def split(text):
    """-> {path relative to the pack: content}. `text` uses plain #anchor links throughout."""
    marks = [m for m in re.finditer(r"(?m)^## (.+)$", text)]
    ends = [m.start() for m in marks[1:]] + [len(text)]
    readme, pages = text[:marks[0].start()], collections.OrderedDict()
    for m, e in zip(marks, ends):
        name, body = m.group(1).strip(), text[m.start():e]
        if name in KEEP:
            readme += body
            continue
        pages[page_name(name)] = body.removesuffix(RULE)
        readme += f"<!--page:{page_name(name)}-->\n"
    where = {a: "README.md" for a in _anchors(readme)}
    for f, p in pages.items():
        where.update({a: f for a in _anchors(p)})

    def link(here):
        def sub(m):
            f = where.get(m.group(1))
            if f is None or f == here:
                return m.group(0)
            if here == "README.md":
                return f"](docs/nodes/{f}#{m.group(1)})"
            return f"]({'../../README.md' if f == 'README.md' else f}#{m.group(1)})"
        return lambda s: re.sub(r"\]\(#([^)\s]+)\)", sub, s)

    out = {}
    for f, p in pages.items():
        p = p.replace('src="docs/', 'src="../').replace("](RUNLOG.md", "](../../RUNLOG.md").replace("](CHANGELOG.md", "](../../CHANGELOG.md")
        p = p.replace("](example_workflows", "](../../example_workflows")
        p = link(f)(re.sub(r"\A## (.+)\n", lambda m: f"# {m.group(1)}\n\n{BACK}\n", p))
        out["docs/nodes/" + f] = p
    out["README.md"] = link("README.md")(readme)
    return out, where


def workflow_notes(where):
    """{path: content} of the example workflows whose note links to the wrong place."""
    out = {}
    pat = re.compile(re.escape(REPO) + r"(?:/blob/main/(?:docs/nodes/[\w-]+|README)\.md)?#([\w-]+)")

    def sub(m):
        f = where.get(m.group(1))
        return m.group(0) if f is None else f"{REPO}/blob/main/{'README.md' if f == 'README.md' else 'docs/nodes/' + f}#{m.group(1)}"

    for p in sorted(glob.glob(os.path.join(ROOT, "example_workflows", "*.json"))):
        s = open(p, encoding="utf-8").read()
        n = pat.sub(sub, s)
        if n != s:
            out[os.path.relpath(p, ROOT)] = n
    return out


def problems(files, where):
    bad = []
    names = {f: _anchors(t) for f, t in files.items()}
    for f, t in files.items():
        if len(t.encode()) > LIMIT:
            bad.append(f"{f} is {len(t.encode()) // 1000} KB; GitHub shows only the first 512. Split it.")
        here = os.path.dirname(f)
        for target in re.findall(r"\]\(([^)\s]+)\)", t) + re.findall(r'(?:src|href)="([^"]+)"', t):
            if re.match(r"[a-z]+:", target):
                m = re.match(re.escape(REPO) + r"/blob/main/([^#]+)", target)
                if m and not os.path.exists(os.path.join(ROOT, m.group(1))) and m.group(1) not in files:
                    bad.append(f"{f}: no file {m.group(1)}")
                continue
            path, _, a = target.partition("#")
            path = os.path.normpath(os.path.join(here, path)) if path else f
            if path not in files and not os.path.exists(os.path.join(ROOT, path)):
                bad.append(f"{f}: no file {target}")
            elif a and a not in names.get(path, ()):
                bad.append(f"{f}: dead link {target}")
    return sorted(set(bad))


def save(text, check=False):
    """Write the files that changed; returns their names."""
    files, where = split(text)
    notes = workflow_notes(where)
    bad = problems(files, where)
    if bad:
        print("readme_pages:\n  " + "\n  ".join(bad))
    changed = []
    for f, s in {**files, **notes}.items():
        p = os.path.join(ROOT, f)
        if not os.path.exists(p) or open(p, encoding="utf-8").read() != s:
            changed.append(f)
            if not check:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, "w", encoding="utf-8", newline="\n").write(s)
    return changed, bad


def main():
    check = "--check" in sys.argv
    changed, bad = save(load(), check)
    print(f"readme_pages: {len(changed)} files {'out of date' if check else 'written'}, {len(bad)} problems")
    if bad or (check and changed):
        sys.exit(1)


if __name__ == "__main__":
    main()
