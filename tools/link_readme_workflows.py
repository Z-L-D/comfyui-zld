"""Put an example-workflow link under every wiring diagram in README.md (rerunnable).

For each `<img src="docs/diagrams/NAME.svg" ...>` the line right after it (before the controls table) becomes
  **Example workflow:** [NAME.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/NAME.json)
when example_workflows/NAME.json exists. Nodes documented as #### parts of a family that shares one diagram get
the family's link just above their own controls table. `--check` only reports diagrams without a workflow or a link.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import readme_pages  # noqa: E402

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOB = "https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/"
IMG = re.compile(r'<img src="docs/diagrams/([\w\-]+)\.svg"')
LINK = re.compile(r"^\*\*Example workflow:\*\* ")


def family_links(lines):
    """A #### node inside a family (### with one shared diagram) gets the family's link above its own table."""
    out, added = [], 0
    block_img = None          # last diagram seen in the current ### block
    sec_start = None          # index in `out` where the current #### section starts
    for line in lines:
        if line.startswith("## ") or line.startswith("### "):
            block_img, sec_start = None, None
        elif line.startswith("#### "):
            sec_start = len(out)
        m = IMG.search(line)
        if m:
            block_img = m.group(1)
        if (line.startswith("| Parameter ") and sec_start is not None and block_img
                and not any(LINK.match(x) or IMG.search(x) for x in out[sec_start:])
                and os.path.exists(os.path.join(PACK, "example_workflows", block_img + ".json"))):
            out += [f"**Example workflow:** [{block_img}.json]({BLOB}{block_img}.json)", ""]
            added += 1
        out.append(line)
    return out, added


def main():
    check = "--check" in sys.argv
    lines = readme_pages.load().split("\n")
    out, missing, changed, i = [], [], 0, 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = IMG.search(line)
        i += 1
        if not m:
            continue
        name = m.group(1)
        # drop an existing link block (blank + link) so reruns don't duplicate it
        j = i
        if j + 1 < len(lines) and lines[j] == "" and LINK.match(lines[j + 1]):
            old = lines[j + 1]
            i = j + 2
        else:
            old = None
        if not os.path.exists(os.path.join(PACK, "example_workflows", name + ".json")):
            missing.append(name)
            if old is not None:
                out += ["", old]
            continue
        new = f"**Example workflow:** [{name}.json]({BLOB}{name}.json)"
        out += ["", new]
        changed += old != new
    out, added = family_links(out)
    changed += added
    if missing:
        print("diagrams without an example workflow:", ", ".join(missing))
    if check:
        print(f"{changed} links missing or out of date")
        sys.exit(1 if changed or missing else 0)
    readme_pages.save("\n".join(out))
    print(f"README: {changed} links added or updated")


if __name__ == "__main__":
    main()
