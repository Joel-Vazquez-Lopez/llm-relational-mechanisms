#!/usr/bin/env python
"""Inventory identifying strings in tracked text files, without changing them."""

import argparse
import csv
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "papers/order-to-role"
PATTERNS = {
    "author name": r"jo[eé]l[ _-]+v[aá]zquez[ _-]+l[oó]pez",
    "GitHub/local username": r"joel-vazquez-lopez|joelvazquezlopez",
    "Hugging Face username": r"\bJovaz\b",
    "cluster username": r"jova3528",
    "cluster/project": r"uppmax(?:2026-1-225)?",
    "cluster name": r"pelle",
    "institution": r"uppsala",
    "email": r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}",
}
HINTS = {
    "author name": ["joel", "joél"],
    "GitHub/local username": ["joel"],
    "Hugging Face username": ["jovaz"],
    "cluster username": ["jova3528"],
    "cluster/project": ["uppmax"],
    "cluster name": ["pelle"],
    "institution": ["uppsala"],
    "email": ["@"],
}
SKIP = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".zip",
    ".gz",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".ico",
}
EXCLUDED = {
    "papers/order-to-role/IDENTIFYING_INFORMATION.md",
    "papers/order-to-role/results/tables/identifying_information.csv",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PAPER / "IDENTIFYING_INFORMATION.md")
    p.add_argument("--csv", type=Path, default=PAPER / "results/tables/identifying_information.csv")
    args = p.parse_args()
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO).decode().split("\0")
    records = []
    skipped = []
    scanned = 0
    patterns = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}
    for name in sorted(filter(None, files)):
        if name in EXCLUDED:
            continue
        path = REPO / name
        if not path.is_file():
            continue
        if path.suffix.lower() in SKIP:
            skipped.append(name)
            continue
        raw = path.read_bytes()
        if b"\0" in raw[:4096]:
            skipped.append(name)
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(name)
            continue
        scanned += 1
        for category, pattern in patterns.items():
            found = sorted({m.group() for m in pattern.finditer(name)}, key=str.casefold)
            if found:
                records.append(
                    {
                        "file": name,
                        "line": "PATH",
                        "category": category,
                        "matches": "; ".join(found),
                    }
                )
        lower = text.casefold()
        active = {k: v for k, v in patterns.items() if any(h in lower for h in HINTS[k])}
        if not active:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            for category, pattern in active.items():
                if category == "email" and "@" not in name:
                    continue
                found = sorted({m.group() for m in pattern.finditer(line)}, key=str.casefold)
                if found:
                    records.append(
                        {
                            "file": name,
                            "line": str(line_no),
                            "category": category,
                            "matches": "; ".join(found),
                        }
                    )
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "line", "category", "matches"])
        w.writeheader()
        w.writerows(records)
    out = [
        "# Identifying-information inventory",
        "",
        "Report only: no identifying strings were removed or replaced. Scan covers every tracked UTF-8 text file in the repository, including root result JSONs/logs, paper materials, scripts and frozen protocols. Line numbers refer to the committed text layout; minified JSON records may occupy a single very long line. `PATH` means the filename itself contains an identifying string. A match is a candidate for review, not an instruction to redact a frozen record.",
        "",
        "The scan includes the author-name spellings, GitHub/local username, Hugging Face username, cluster username, cluster/project ID, cluster name, institution and email patterns defined in [identifying_information.py](analysis/identifying_information.py). Source code containing those search patterns is included. This report and its CSV are excluded to avoid recursive self-matches. Git history, binary metadata and external releases are outside this text-file scan.",
        "",
        f"Scanned **{scanned} text files**; found **{len(records)} category/line matches** in **{len({r['file'] for r in records})} files**. The complete category-level list is [identifying_information.csv](results/tables/identifying_information.csv).",
        "",
        "Re-run after staging the intended files: `python papers/order-to-role/analysis/identifying_information.py`. The command uses `git ls-files`; untracked files are not included.",
        "",
        "## Every matching file and line",
        "",
        "| File | Lines / filename | Matched categories |",
        "|:--|:--|:--|",
    ]
    for name in sorted({r["file"] for r in records}):
        rr = [r for r in records if r["file"] == name]
        lines = sorted({int(r["line"]) for r in rr if r["line"] != "PATH"})
        spans = []
        for n in lines:
            if spans and n == spans[-1][-1] + 1:
                spans[-1].append(n)
            else:
                spans.append([n])
        display = ", ".join(str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}" for s in spans)
        if any(r["line"] == "PATH" for r in rr):
            display = "PATH" + ("; " + display if display else "")
        cats = ", ".join(sorted({r["category"] for r in rr}))
        out.append(f"| `{name}` | {display} | {cats} |")
    out += [
        "",
        "## Files excluded from the text scan",
        "",
        "These binary/non-UTF-8 files need a separate metadata and rendered-content check before an anonymous release. Exclusion is not a finding that they are anonymous.",
        "",
    ]
    out += ["- `" + n + "`" for n in skipped]
    args.out.write_text("\n".join(out) + "\n")
    print(
        scanned,
        "text files;",
        len(records),
        "matches in",
        len({r["file"] for r in records}),
        "files",
    )


if __name__ == "__main__":
    main()
