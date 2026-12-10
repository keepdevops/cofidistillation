"""Relative links in the Markdown docs must point at files that exist."""
from __future__ import annotations

import re

from distill.infra.paths import project_dir

LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def test_relative_doc_links_resolve():
    root = project_dir()
    docs = [*root.glob("*.md"), *root.glob("docs/*.md"), *root.glob("*/README.md")]
    broken = [
        f"{md.relative_to(root)} -> {target}"
        for md in docs
        for target in LINK.findall(md.read_text())
        if not target.startswith(("http", "mailto")) and not (md.parent / target).exists()
    ]
    assert not broken, "broken doc links:\n  " + "\n  ".join(broken)
