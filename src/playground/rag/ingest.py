"""폴더의 문서를 읽어 청크로 쪼개고 벡터 저장소에 넣는다.

    uv run rag-ingest              # data/docs
    uv run rag-ingest my/notes     # 다른 폴더
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playground.rag.chunking import chunk_document
from playground.rag.store import replace_source

EXTENSIONS = {".md", ".txt"}


def ingest(folder: Path) -> int:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix in EXTENSIONS)
    total = 0
    for path in files:
        source = path.relative_to(folder).as_posix()
        chunks = chunk_document(path.read_text(encoding="utf-8"), source)
        replace_source(source, chunks)
        print(f"  {source}: 청크 {len(chunks)}개")
        total += len(chunks)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default="data/docs", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"폴더가 없습니다: {args.folder}")
    total = ingest(args.folder)
    print(f"완료: 청크 {total}개 저장")


if __name__ == "__main__":
    main()
