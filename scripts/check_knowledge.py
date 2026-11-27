"""Validate knowledge files in data/knowledge/ before ingesting.

Usage:
    python scripts/check_knowledge.py
"""

import datetime
import pathlib
import sys

import frontmatter

KNOWLEDGE_DIR = pathlib.Path("data/knowledge")
REQUIRED_KEYS = {"id", "category", "lang", "updated"}
ALLOWED_CATEGORIES = {"policy", "service", "local"}


def check_file(path: pathlib.Path) -> list[str]:
    errors: list[str] = []
    raw = path.read_text(encoding="utf-8")

    if not raw.startswith("---"):
        errors.append("frontmatter must start with '---' (3 dashes) on the first line")
        return errors

    post = frontmatter.loads(raw)
    meta = post.metadata

    missing = REQUIRED_KEYS - meta.keys()
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")

    if meta.get("id") != path.stem:
        errors.append(f"id '{meta.get('id')}' should equal file name '{path.stem}'")

    if "category" in meta and meta["category"] not in ALLOWED_CATEGORIES:
        errors.append(
            f"category '{meta['category']}' not in {sorted(ALLOWED_CATEGORIES)}"
        )

    if "updated" in meta and not isinstance(meta["updated"], datetime.date):
        errors.append(f"updated '{meta['updated']}' should be YYYY-MM-DD")

    if len(post.content.strip()) < 20:
        errors.append("content is empty or too short")

    if post.content.count("\n# ") + post.content.startswith("# ") > 1:
        errors.append("more than one '# ' title; use one title per file")

    return errors


def main() -> int:
    files = sorted(KNOWLEDGE_DIR.glob("*.md"))
    if not files:
        print(f"No .md files found in {KNOWLEDGE_DIR}")
        return 1

    failed = 0
    for path in files:
        errors = check_file(path)
        if errors:
            failed += 1
            print(f"FAIL {path.name}")
            for e in errors:
                print(f"     - {e}")
        else:
            print(f"OK   {path.name}")

    print(f"\n{len(files) - failed}/{len(files)} files OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
