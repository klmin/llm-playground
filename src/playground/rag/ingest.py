"""폴더의 문서를 읽어 청크로 쪼개고 벡터 저장소에 넣는다.

형식: .md .txt .pdf .docx .hwp .hwpx (rag/readers.py).

    uv run rag-ingest              # data/docs
    uv run rag-ingest my/notes     # 다른 폴더
    uv run rag-ingest --size 200 --overlap 40   # 청크 크기 바꿔 보기 (기존 청크는 교체된다)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playground.rag.chunking import chunk_pages
from playground.rag.index_events import fingerprint
from playground.rag.isolated import read
from playground.rag.readers import Unreadable, supported
from playground.rag.store import remove_missing, replace_source


def ingest(folder: Path, size: int = 400, overlap: int = 80) -> int:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and supported(p))
    root = folder.resolve().as_posix()
    total = 0
    sources: set[str] = set()
    for path in files:
        source = path.relative_to(folder).as_posix()
        try:
            pages = read(path)
        except Unreadable as e:
            # sources에 넣지 않으므로 예전에 색인한 내용도 아래에서 지운다 (옛 내용으로 답하지 않게)
            print(f"  {source}: 건너뜀 ({e})")
            continue
        chunks = chunk_pages(pages, source, size, overlap)
        # 증분 색인과 같은 fingerprint를 남겨, 내용이 그대로면 다음 이벤트·맞춰 보기가 건너뛴다
        extra = {"size": size, "overlap": overlap, "fingerprint": fingerprint(pages, size, overlap)}
        replace_source(source, chunks, folder=root, extra=extra)
        sources.add(source)
        print(f"  {source}: 청크 {len(chunks)}개")
        total += len(chunks)
    # 지난번 색인 뒤에 지우거나 이름을 바꾼 문서가 검색에 남지 않게 정리한다
    for source in remove_missing(root, sources):
        print(f"  {source}: 폴더에 없어 색인에서 지움")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default="data/docs", type=Path)
    parser.add_argument("--size", type=int, default=400, help="청크 최대 글자 수")
    parser.add_argument("--overlap", type=int, default=80, help="이웃 청크가 겹치는 글자 수")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"폴더가 없습니다: {args.folder}")
    if args.size <= 0 or not 0 <= args.overlap < args.size:
        parser.error("--size는 1 이상, --overlap은 0 이상 size 미만이어야 합니다")
    try:
        total = ingest(args.folder, args.size, args.overlap)
    except ConnectionError as e:  # 검색 서버가 꺼져 있다. 켜는 법이 메시지에 있다
        sys.exit(str(e))
    print(f"완료: 청크 {total}개 저장")


if __name__ == "__main__":
    main()
