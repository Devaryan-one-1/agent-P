from pathlib import Path

from app import db

KNOWLEDGE_BASE = Path(__file__).resolve().parents[1] / "knowledge_base"


def parse(path: Path) -> list[tuple[str, str, str]]:
    """Read one database row for each level-two heading in a Markdown file."""
    rows = []
    for entry in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        title, _, content = entry.partition("\n")
        rows.append((path.stem, title.strip(), content.strip()))
    return rows


def main() -> None:
    sections = {path.stem: parse(path) for path in sorted(KNOWLEDGE_BASE.glob("*.md"))}
    if not sections:
        raise SystemExit(f"No Markdown files found in {KNOWLEDGE_BASE}")

    with db.connect() as conn, conn.transaction(), conn.cursor() as cursor:
        for rows in sections.values():
            cursor.executemany(
                """
                insert into knowledge_base (section, title, content) values (%s, %s, %s)
                on conflict (section, title) do update
                set content = excluded.content, updated_at = now()
                """,
                rows,
            )

    for section, rows in sections.items():
        print(f"{section}: {len(rows)} entries")


if __name__ == "__main__":
    main()
