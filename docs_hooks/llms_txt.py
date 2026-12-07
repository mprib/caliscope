"""MkDocs hook that emits llms.txt, llms-full.txt, and raw Markdown mirrors."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _iter_nav_entries(nav: list[Any], section: str = "Documentation") -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for item in nav:
        if isinstance(item, dict):
            for title, target in item.items():
                if isinstance(target, str):
                    entries.append((section, str(title), target))
                elif isinstance(target, list):
                    entries.extend(_iter_nav_entries(target, section=str(title)))
        elif isinstance(item, str):
            entries.append((section, Path(item).stem.replace("_", " ").title(), item))
    return entries


def _first_summary_line(markdown_text: str) -> str:
    in_fence = False
    in_frontmatter = False
    lines = markdown_text.splitlines()
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if idx == 0 and line == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if line == "---":
                in_frontmatter = False
            continue
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        if line.startswith(("#", "!", "<", "|", "---", "===", "!!!", "???")):
            continue
        if line.startswith(("- ", "* ", "> ")):
            continue
        # Strip inline markdown links and backticks for a clean single-sentence index line.
        cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        cleaned = cleaned.replace("`", "").strip()
        if cleaned:
            first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
            return first_sentence
    return ""


def on_post_build(config: dict[str, Any]) -> None:
    docs_dir = Path(config["docs_dir"])
    site_dir = Path(config["site_dir"])
    site_name = str(config.get("site_name", "Documentation"))
    site_description = str(config.get("site_description", "")).strip()
    site_url = str(config.get("site_url", "")).rstrip("/")

    nav = config.get("nav") or []
    entries = _iter_nav_entries(nav)

    sections: dict[str, list[tuple[str, str, str]]] = {}
    full_chunks: list[str] = [f"# {site_name}"]
    if site_description:
        full_chunks.append(f"> {site_description}")

    for section, title, rel_path in entries:
        src_path = docs_dir / rel_path
        if not src_path.is_file():
            continue

        content = src_path.read_text(encoding="utf-8")

        # Mirror raw Markdown into the built site root so <site_url>/<rel_path> works directly.
        dst_path = site_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(content, encoding="utf-8")

        summary = _first_summary_line(content)
        sections.setdefault(section, []).append((title, rel_path, summary))

        page_url = f"{site_url}/{rel_path}" if site_url else rel_path
        full_chunks.append(f"---\n\n<!-- source: {page_url} -->\n\n{content.strip()}")

    llms_lines: list[str] = [f"# {site_name}", ""]
    if site_description:
        llms_lines.extend([f"> {site_description}", ""])

    full_url = f"{site_url}/llms-full.txt" if site_url else "llms-full.txt"
    llms_lines.extend(
        [
            f"Full single-file Markdown export: [{full_url}]({full_url})",
            "",
        ]
    )

    for section, items in sections.items():
        llms_lines.append(f"## {section}")
        llms_lines.append("")
        for title, rel_path, summary in items:
            url = f"{site_url}/{rel_path}" if site_url else rel_path
            if summary:
                llms_lines.append(f"- [{title}]({url}): {summary}")
            else:
                llms_lines.append(f"- [{title}]({url})")
        llms_lines.append("")

    (site_dir / "llms.txt").write_text("\n".join(llms_lines).rstrip() + "\n", encoding="utf-8")
    (site_dir / "llms-full.txt").write_text("\n\n".join(full_chunks).rstrip() + "\n", encoding="utf-8")
