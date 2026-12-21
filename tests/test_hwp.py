"""한글 문서(HWP 5.0, HWPX) 읽기. 테스트 파일은 tests/hwp_files.py가 형식대로 만든다."""

import random
import struct
import tracemalloc
import zlib

import pytest

from hwp_files import (
    control,
    control_char,
    doc_info,
    header,
    hp,
    hp_runs,
    hp_table,
    para,
    record,
    section,
    sub_list,
    table,
    write_hwp,
    write_hwpx,
)
from playground.rag import hwp
from playground.rag.hwp import CHAR_SHAPE, PARA_CHAR_SHAPE, PARA_HEADER, PARA_TEXT
from playground.rag.readers import MB, Limits, Unreadable, read


def text_of(path, limits=None) -> str:
    pages = read(path, limits or Limits())
    assert len(pages) == 1 and pages[0].number is None
    return pages[0].text


# HWP 5.0


def test_HWP는_문단과_표를_본문_순서대로_읽고_머리말은_뺀다(tmp_path):
    rows = [["구분", "한도"], ["국내", "10만 원"]]
    body = (
        para(0, "출장 규정", control(1, b"head", para(2, "회사 머리말")))
        + para(0, "숙박비 한도" + control_char(11), table(1, rows))
        + para(0, "끝 문단")
    )
    path = write_hwp(tmp_path / "a.hwp", [body])
    assert text_of(path) == (
        "출장 규정\n\n숙박비 한도\n\n구분 | 한도\n\n국내 | 10만 원\n\n끝 문단"
    )


def test_HWP_표_캡션은_칸이_아니라_표_앞의_글이다(tmp_path):
    body = para(0, control_char(11), table(1, [["가", "나"]], caption="표 1 숙박비"))
    assert text_of(write_hwp(tmp_path / "a.hwp", [body])) == "표 1 숙박비\n\n가 | 나"


def test_HWP_글상자_각주처럼_개체_안의_문단도_읽는다(tmp_path):
    footnote = control(1, b"fn  ", record(0x48, 2, b"\x00" * 8), para(2, "각주 내용"))
    path = write_hwp(tmp_path / "a.hwp", [para(0, "본문" + control_char(17), footnote)])
    assert text_of(path) == "본문\n\n각주 내용"


def test_HWP_글_속의_제어_문자는_빼고_탭_줄바꿈은_공백_줄바꿈으로(tmp_path):
    # 18: 자동 번호(8칸), 9: 탭(8칸), 10: 줄 바꿈(1칸), 30: 묶음 빈칸(1칸)
    text = "표 " + control_char(18) + " 위" + control_char(9) + "다음\n줄\x1e끝"
    path = write_hwp(tmp_path / "a.hwp", [para(0, text)])
    assert text_of(path) == "표 위 다음\n줄 끝"


def test_HWP_구역은_번호_순서대로_읽고_압축하지_않은_파일도_읽는다(tmp_path):
    sections = [para(0, f"구역 {i}") for i in range(3)]
    path = write_hwp(tmp_path / "a.hwp", sections, compressed=False)
    assert text_of(path) == "구역 0\n\n구역 1\n\n구역 2"
    names = [["BodyText", f"Section{i}"] for i in (10, 2, 0)] + [["DocInfo"]]
    assert hwp._sections(names) == ["BodyText/Section0", "BodyText/Section2", "BodyText/Section10"]


def test_HWP_4095바이트가_넘는_레코드는_뒤따르는_크기를_읽는다(tmp_path):
    long = "가" * 3000  # 6000바이트
    path = write_hwp(tmp_path / "a.hwp", [para(0, long) + para(0, "다음")])
    assert text_of(path) == f"{long}\n\n다음"


@pytest.mark.parametrize(
    ("flags", "reason"), [(2, "암호가 걸린 HWP"), (4, "배포용 문서")]
)
def test_암호_문서와_배포용_문서는_읽지_못한다(tmp_path, flags, reason):
    path = write_hwp(tmp_path / "a.hwp", [para(0, "비밀")], flags=flags)
    with pytest.raises(Unreadable, match=reason):
        read(path)


def test_HWP_잘린_레코드나_본문이_없는_파일은_읽지_못한다(tmp_path):
    cut = struct.pack("<I", PARA_TEXT | 100 << 20) + b"\x00" * 10  # 100바이트라더니 10바이트
    with pytest.raises(Unreadable, match="잘렸습니다"):
        read(write_hwp(tmp_path / "cut.hwp", [cut]))
    with pytest.raises(Unreadable, match="본문"):
        read(write_hwp(tmp_path / "empty.hwp", []))


def test_HWP_본문을_풀면서_상한을_넘으면_멈춘다(tmp_path):
    # 0으로 채운 1MB는 압축하면 1KB 남짓이다
    path = write_hwp(tmp_path / "bomb.hwp", [b"\x00" * MB])
    with pytest.raises(Unreadable, match="풀었을 때 너무 큽니다"):
        read(path, Limits(max_unzipped=MB // 2))


def test_HWP_구역을_여러_개_풀어도_합으로_상한을_본다(tmp_path):
    path = write_hwp(tmp_path / "a.hwp", [b"\x00" * (MB // 2)] * 3)
    read(path, Limits(max_unzipped=2 * MB))
    with pytest.raises(Unreadable, match="풀었을 때 너무 큽니다"):
        read(path, Limits(max_unzipped=MB))


def test_HWP_압축하지_않은_본문도_읽기_전에_구역들의_합으로_상한을_본다(tmp_path):
    path = write_hwp(tmp_path / "a.hwp", [para(0, "가" * 3000)] * 2, compressed=False)
    read(path, Limits(max_unzipped=13_000))  # 구역 하나 6KB 남짓, 둘이면 12KB 남짓
    with pytest.raises(Unreadable, match="풀었을 때 너무 큽니다"):
        read(path, Limits(max_unzipped=10_000))


def test_HWP는_문단을_모으다가_글자_수_상한을_넘으면_멈춘다(tmp_path):
    path = write_hwp(tmp_path / "a.hwp", [para(0, "가" * 40) * 10])
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))


def test_HWP_끝_표시_없이_끊긴_압축_본문은_읽지_못한다(tmp_path):
    # 문단은 온전히 풀리지만 스트림이 끝나지 않았다. 일부 내용으로 옛 청크를 바꾸면 안 된다.
    # 압축해도 4096바이트가 넘게 해서 테스트 파일이 스트림 뒤를 0으로 채우지 않게 한다
    noise = "".join(chr(0xAC00 + b * 41 % 11172) for b in random.Random(0).randbytes(4000))
    path = write_hwp(tmp_path / "a.hwp", [para(0, noise)], finish=zlib.Z_SYNC_FLUSH)
    assert write_hwp(tmp_path / "ok.hwp", [para(0, noise)]) and text_of(tmp_path / "ok.hwp")
    with pytest.raises(Unreadable, match="끊겼습니다"):
        read(path)


def test_HWP_빈_레코드가_아주_많아도_모아_두지_않는다(tmp_path):
    # 0바이트 4MB = 크기 0인 레코드 100만 개. 압축하면 작아 파일 크기 상한으로는 못 막는다
    path = write_hwp(tmp_path / "a.hwp", [b"\x00" * (4 * MB)])
    tracemalloc.start()
    try:
        assert text_of(path) == ""
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20 * MB  # 풀어 둔 본문(4MB) 정도. 레코드를 모으면 수백 MB


def test_HWP_표_칸의_글도_모으면서_글자_수_상한을_본다(tmp_path, monkeypatch):
    # 표를 다 모은 뒤에 세면 큰 표 하나가 메모리를 다 쓴다. 넘는 칸에서 멈춘다
    rows = [["가" * 40, "나" * 40]] * 50
    path = write_hwp(tmp_path / "a.hwp", [para(0, control_char(11), table(1, rows))])
    read_cells = []
    original = hwp._para_text
    monkeypatch.setattr(hwp, "_para_text", lambda *a: read_cells.append(1) or original(*a))
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=200))
    assert len(read_cells) < 10


def test_HWP_표_칸_안의_글상자는_새_칸이_아니라_그_칸의_글이다(tmp_path):
    box = control(3, b"gso ", record(0x48, 4, b"\x00" * 16), para(4, "글상자"))
    head = [struct.pack("<HHIHHHH", 1, 0, 0, c, 0, 1, 1) + b"\x00" * 20 for c in (0, 1)]
    cells = record(0x48, 2, head[0]) + para(2, "칸" + control_char(11), box)
    cells += record(0x48, 2, head[1]) + para(2, "다음 칸")
    outer = control(1, b"tbl ", record(0x4D, 2, b"\x00" * 20), cells)
    path = write_hwp(tmp_path / "a.hwp", [para(0, control_char(11), outer)])
    assert text_of(path) == "칸 글상자 | 다음 칸"


def test_HWP_표_안의_표는_바깥_칸의_글이_된다(tmp_path):
    inner = table(3, [["안1", "안2"]])
    cell = para(2, "칸" + control_char(11), inner)
    head = struct.pack("<HHIHHHH", 1, 0, 0, 0, 0, 1, 1) + b"\x00" * 20
    outer = control(1, b"tbl ", record(0x4D, 2, b"\x00" * 20), record(0x48, 2, head) + cell)
    path = write_hwp(tmp_path / "a.hwp", [para(0, "앞" + control_char(11), outer)])
    assert text_of(path) == "앞\n\n칸 안1 | 안2"


def test_HWP_아주_긴_문단은_다_바꾸기_전에_글자_수_상한에서_멈춘다(tmp_path, monkeypatch):
    # 한 문단 1MB는 작게 압축돼 파일 크기 상한을 지난다. 다 바꾼 뒤에 세면 메모리를 다 쓴다
    path = write_hwp(tmp_path / "a.hwp", [para(0, "가" * (MB // 2))])
    kept = []
    original = hwp._para_text
    monkeypatch.setattr(hwp, "_para_text", lambda *a: kept.append(r := original(*a)) or r)
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))
    assert [(len(text), whole) for text, whole in kept] == [(101, False)]


def test_HWP_표_칸_안의_긴_문단은_모으는_중인_칸_글까지_빼고_멈춘다(tmp_path, monkeypatch):
    rows = [["가" * 80, "나" * (MB // 2)]]
    path = write_hwp(tmp_path / "a.hwp", [para(0, control_char(11), table(1, rows))])
    kept = []
    original = hwp._para_text
    monkeypatch.setattr(hwp, "_para_text", lambda *a: kept.append(r := original(*a)) or r)
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))
    # 칸마다 구분자 3 + 첫 칸 80자·문단 구분 1 + 둘째 칸 구분자 3 = 87 → 남은 13자를 넘는 14칸에서
    assert [(len(t), whole) for t, whole in kept] == [(0, True), (80, True), (14, False)]


def test_HWP_공백뿐인_긴_문단도_상한을_넘으면_거절한다(tmp_path):
    # 멈춘 자리까지가 공백이면 정리 후 빈 글이 되어 남은 내용을 조용히 버릴 수 있다
    path = write_hwp(tmp_path / "a.hwp", [para(0, " " * 1000 + "뒤의 내용")])
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))


def test_HWP_다_읽은_표의_칸_글은_모으던_셈에서_풀고_한_번만_센다(tmp_path):
    rows = [["가" * 30, "나" * 30]]
    body = para(0, control_char(11), table(1, rows)) + para(0, "다" * 20)
    path = write_hwp(tmp_path / "a.hwp", [body])
    assert len(text_of(path, Limits(max_chars=90))) == 63 + 2 + 20


def test_HWP_빈_칸만_아주_많은_표도_칸_구분자로_세어_상한에_걸린다(tmp_path):
    head = struct.pack("<HHIHHHH", 1, 0, 0, 0, 0, 1, 1) + b"\x00" * 20
    cells = record(0x48, 2, head) * 1000
    outer = control(1, b"tbl ", record(0x4D, 2, b"\x00" * 20), cells)
    path = write_hwp(tmp_path / "a.hwp", [para(0, control_char(11), outer)])
    assert text_of(path) == ""  # 다 빈 행은 내지 않는다
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))


@pytest.mark.parametrize("tail", [b"\x43", b"\x43\x00", b"\x43\x00\x10"])
def test_HWP_본문_끝에_잘린_레코드_머리가_남으면_읽지_못한다(tmp_path, tail):
    path = write_hwp(tmp_path / "a.hwp", [para(0, "앞 문단") + tail])
    with pytest.raises(Unreadable, match="잘렸습니다"):
        read(path)


BODY = "본문 문단입니다. " * 4


@pytest.mark.parametrize("compressed", [True, False])
def test_HWP_앞쪽의_큰_글자_문단을_제목으로_알아본다(tmp_path, compressed):
    # 글자 모양 0은 10pt, 1은 20pt. 두 문단에 걸친 제목은 한 줄로 잇는다
    body = (
        para(0, "출장", shapes=[(0, 1)])
        + para(0, "규정", shapes=[(0, 1)])
        + para(0, BODY, shapes=[(0, 0)])
    )
    path = write_hwp(tmp_path / "a.hwp", [body], info=doc_info(1000, 2000), compressed=compressed)
    assert text_of(path) == f"# 출장 규정\n{BODY.strip()}"


def test_HWP_문단의_크기는_글자를_가장_많이_차지한_글자_모양이다(tmp_path):
    # 첫 글자만 큰 본문 문단은 제목이 아니다
    body = para(0, "큰" + BODY, shapes=[(0, 1), (1, 0)]) + para(0, "규정", shapes=[(0, 1)])
    path = write_hwp(tmp_path / "a.hwp", [body], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 규정\n큰{BODY.strip()}"


def test_HWP_문단_크기는_개체_자리_제어_코드가_아닌_남는_글자로_단다(tmp_path):
    # 첫 8칸(개체 자리)만 20pt이고 보이는 글은 모두 10pt다
    first = para(0, control_char(11) + "안내 문구", shapes=[(0, 1), (8, 0)])
    body = first + para(0, BODY, shapes=[(0, 0)])
    path = write_hwp(tmp_path / "a.hwp", [body], info=doc_info(1000, 2000))
    assert text_of(path) == f"안내 문구\n\n{BODY.strip()}"


def test_HWP_개체_안의_문단은_제목으로_보지_않는다(tmp_path):
    big = para(2, "글상자 큰 글자", shapes=[(0, 1)])
    box = para(0, control_char(11), control(1, b"gso ", big), shapes=[(0, 0)])
    body = box + para(0, BODY, shapes=[(0, 0)])
    path = write_hwp(tmp_path / "a.hwp", [body], info=doc_info(1000, 2000))
    assert not text_of(path).startswith("#")


def test_HWP_제목과_본문_크기는_앞쪽_글_문단만_보고_정한다(tmp_path):
    # 빈 문단(PARA_TEXT 없이 글자 모양만 있다)은 세지 않고, 앞 문단의 글을 다시 쓰지 않는다.
    # 제목 바로 뒤의 빈 줄은 제목 글자 모양을 그대로 갖기도 한다
    empty = record(PARA_HEADER, 0, b"\x00" * 22) + record(
        PARA_CHAR_SHAPE, 1, struct.pack("<II", 0, 1)
    )
    short = empty + para(0, "짧은 본문", shapes=[(0, 0)])
    front = para(0, "출장 규정", shapes=[(0, 1)]) + short * (hwp.TITLE_BLOCKS - 1)
    late = para(0, "뒤쪽의 큰 글자 " * 5, shapes=[(0, 1)]) * 30  # 다 보면 본문 크기가 20pt
    path = write_hwp(tmp_path / "a.hwp", [front + late], info=doc_info(1000, 2000))
    assert text_of(path).startswith("# 출장 규정\n짧은 본문")


def test_HWP_앞쪽_본문에_같은_글이_있으면_뒤쪽의_큰_글자만_제목으로_본다(tmp_path):
    small = para(0, "적용 대상", shapes=[(0, 0)])
    big = para(0, "적용 대상", shapes=[(0, 1)])
    near = small + para(0, BODY, shapes=[(0, 0)]) + big
    path = write_hwp(tmp_path / "a.hwp", [near], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상\n\n{BODY.strip()}"
    # 큰 글자 문단이 앞쪽 8줄 밖이면 제목을 달지 않는다 (앞쪽 본문을 지우지 않는다)
    longer = para(0, "적용 대상 안내", shapes=[(0, 0)])
    body = longer + big + para(0, BODY, shapes=[(0, 0)]) + small
    path = write_hwp(tmp_path / "c.hwp", [body], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상 안내\n\n{BODY.strip()}\n\n적용 대상"
    far = small + para(0, BODY, shapes=[(0, 0)]) * 9 + big
    path = write_hwp(tmp_path / "b.hwp", [far], info=doc_info(1000, 2000))
    assert text_of(path).startswith("적용 대상\n\n본문")


def test_HWP_개체_안의_같은_글도_제목_앞의_글로_센다(tmp_path):
    # 글상자 "적용 대상"(10pt)이 먼저 나오면 그 줄은 제목 줄이 아니다
    box = para(2, "적용 대상", shapes=[(0, 0)])
    anchor = para(0, control_char(11), control(1, b"gso ", box), shapes=[(0, 0)])
    big = para(0, "적용 대상", shapes=[(0, 1)])
    near = anchor + para(0, BODY, shapes=[(0, 0)]) + big
    path = write_hwp(tmp_path / "a.hwp", [near], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상\n\n{BODY.strip()}"
    far = anchor + para(0, BODY, shapes=[(0, 0)]) * 9 + big
    path = write_hwp(tmp_path / "b.hwp", [far], info=doc_info(1000, 2000))
    assert text_of(path).startswith("적용 대상\n\n본문")
    # 한 칸짜리 표 행도 같다
    cell = para(0, control_char(11), table(1, [["적용 대상"]]), shapes=[(0, 0)])
    body = cell + para(0, BODY, shapes=[(0, 0)]) + big
    path = write_hwp(tmp_path / "c.hwp", [body], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상\n\n{BODY.strip()}"


def test_HWP_문단_안_줄_바꿈이_있어도_제목_자리를_맞게_찾는다(tmp_path):
    small = para(0, "적용 대상\n안내 문구", shapes=[(0, 0)])
    big = para(0, "적용 대상", shapes=[(0, 1)])
    far = small + para(0, BODY, shapes=[(0, 0)]) * 9 + big
    path = write_hwp(tmp_path / "a.hwp", [far], info=doc_info(1000, 2000))
    assert text_of(path).startswith("적용 대상\n안내 문구\n\n본문")
    near = small + para(0, BODY, shapes=[(0, 0)]) + big
    path = write_hwp(tmp_path / "b.hwp", [near], info=doc_info(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상\n안내 문구\n\n{BODY.strip()}"


def test_HWP_글자_모양_레코드가_없는_문단에_다른_문단의_글자_모양을_쓰지_않는다(tmp_path):
    bare = para(0, "출장 규정")  # PARA_CHAR_SHAPE가 없다
    empty = record(PARA_HEADER, 0, b"\x00" * 22) + record(
        PARA_CHAR_SHAPE, 1, struct.pack("<II", 0, 1)
    )
    nested = control(1, b"gso ", para(2, "", shapes=[(0, 1)]))
    body = para(0, BODY, shapes=[(0, 0)])
    for between in (empty, nested):
        path = write_hwp(tmp_path / "a.hwp", [bare + between + body], info=doc_info(1000, 2000))
        assert not text_of(path).startswith("#")


def test_HWP_제목은_첫_구역에서만_찾는다(tmp_path):
    first = para(0, "본문", shapes=[(0, 0)])
    second = para(0, "둘째 구역 큰 글자", shapes=[(0, 1)]) + para(0, BODY, shapes=[(0, 0)])
    path = write_hwp(tmp_path / "a.hwp", [first, second], info=doc_info(1000, 2000))
    assert not text_of(path).startswith("#")


@pytest.mark.parametrize(
    ("info", "shape"),
    [
        (None, 1),  # DocInfo가 없다
        (doc_info(1000, 2000), 7),  # 없는 글자 모양 번호
        # 기준 크기까지 오지 않는 글자 모양 (뒤의 30pt 모양들과 번호가 밀리지 않아야 한다)
        (doc_info(1000) + record(CHAR_SHAPE, 1, b"\x00" * 42) + doc_info(3000), 1),
    ],
)
def test_HWP_글자_모양을_알_수_없으면_제목_없이_읽는다(tmp_path, info, shape):
    body = para(0, "출장 규정", shapes=[(0, shape)]) + para(0, BODY, shapes=[(0, 0)])
    path = write_hwp(tmp_path / "a.hwp", [body], info=info)
    assert text_of(path) == f"출장 규정\n\n{BODY.strip()}"


def test_HWP_글자_모양_목록도_풀었을_때_크기_상한에_넣는다(tmp_path):
    info = doc_info(*[1000] * 2000)  # 약 150KB
    path = write_hwp(tmp_path / "a.hwp", [para(0, "본문")], info=info)
    with pytest.raises(Unreadable, match="풀었을 때"):
        read(path, Limits(max_unzipped=100_000))


# HWPX


def test_HWPX_표_캡션은_행_앞에_따로_낸다(tmp_path):
    xml = section(hp("", hp_table([["국내", "10만 원"]], caption="숙박비 한도")))
    assert text_of(write_hwpx(tmp_path / "a.hwpx", [xml])) == "숙박비 한도\n\n국내 | 10만 원"


def test_HWPX_표_칸의_글도_모으면서_글자_수_상한을_본다(tmp_path, monkeypatch):
    cell = "".join(hp("가" * 40) for _ in range(100))
    xml = section(hp("", hp_table([["X"]]).replace(hp("X"), cell)))
    path = write_hwpx(tmp_path / "a.hwpx", [xml])
    seen = []
    original = hwp._hwpx_text
    monkeypatch.setattr(hwp, "_hwpx_text", lambda t: seen.append(1) or original(t))
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))
    assert len(seen) < 5


def test_HWPX_빈_칸만_아주_많은_행도_칸_구분자로_세어_상한에_걸린다(tmp_path):
    xml = section(hp("", hp_table([[""] * 1000])))
    path = write_hwpx(tmp_path / "a.hwpx", [xml])
    assert text_of(path) == ""
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))


def test_HWPX_글_조각이_아주_많은_문단도_모으면서_상한을_본다(tmp_path, monkeypatch):
    pieces = "".join(f"<hp:t>{'가' * 40}</hp:t>" for _ in range(100))
    xml = section(f"<hp:p><hp:run>{pieces}</hp:run></hp:p>")
    path = write_hwpx(tmp_path / "a.hwpx", [xml])
    seen = []
    original = hwp._hwpx_text
    monkeypatch.setattr(hwp, "_hwpx_text", lambda t: seen.append(1) or original(t))
    with pytest.raises(Unreadable, match="뽑은 글이 너무 깁니다"):
        read(path, Limits(max_chars=100))
    assert len(seen) < 5


def test_HWPX_다_읽은_행의_칸_글은_모으던_셈에서_풀고_한_번만_센다(tmp_path):
    xml = section(hp("", hp_table([["가" * 30, "나" * 30]])), hp("다" * 20))
    path = write_hwpx(tmp_path / "a.hwpx", [xml])
    assert len(text_of(path, Limits(max_chars=90))) == 63 + 2 + 20


def test_HWPX_글_속의_줄바꿈과_탭은_낱말을_가른다(tmp_path):
    xml = section(hp("출장<hp:lineBreak/>규정<hp:tab/>국내<!-- 메모 --><hp:markpenBegin/>끝"))
    assert text_of(write_hwpx(tmp_path / "a.hwpx", [xml])) == "출장\n규정 국내끝"



def test_HWPX는_문단과_표를_본문_순서대로_읽고_머리말은_뺀다(tmp_path):
    header = f"<hp:ctrl><hp:header>{sub_list(hp('회사 머리말'))}</hp:header></hp:ctrl>"
    xml = section(
        hp("출장 규정", header),
        hp("숙박비 한도", hp_table([["구분", "한도"], ["국내", "10만 원"]])),
        hp("끝 문단"),
    )
    path = write_hwpx(tmp_path / "a.hwpx", [xml])
    assert text_of(path) == "출장 규정\n\n숙박비 한도\n\n구분 | 한도\n\n국내 | 10만 원\n\n끝 문단"


def test_HWPX_각주_글상자_안의_문단도_읽는다(tmp_path):
    footnote = f"<hp:ctrl><hp:footNote>{sub_list(hp('각주 내용'))}</hp:footNote></hp:ctrl>"
    box = f"<hp:rect><hp:drawText>{sub_list(hp('글상자 내용'))}</hp:drawText></hp:rect>"
    path = write_hwpx(tmp_path / "a.hwpx", [section(hp("본문", footnote, box))])
    assert text_of(path) == "본문\n\n각주 내용\n\n글상자 내용"


def test_HWPX_구역은_번호_순서대로_읽는다(tmp_path):
    path = write_hwpx(tmp_path / "a.hwpx", [section(hp(f"구역 {i}")) for i in range(11)])
    assert text_of(path).split("\n\n")[-2:] == ["구역 9", "구역 10"]


def test_HWPX는_XML_엔티티를_펼치지_않는다(tmp_path):
    doctype = (
        '<!DOCTYPE hs:sec [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">'
        '<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">]>'
    )
    path = write_hwpx(tmp_path / "a.hwpx", [section(hp("앞 &c; 뒤"), doctype=doctype)])
    assert "aaaa" not in text_of(path)


def test_HWPX_본문이_없거나_풀면_너무_크면_읽지_못한다(tmp_path):
    with pytest.raises(Unreadable, match="본문"):
        read(write_hwpx(tmp_path / "empty.hwpx", []))
    path = write_hwpx(tmp_path / "bomb.hwpx", [section(hp("가"))], {"big.bin": b"\x00" * MB})
    with pytest.raises(Unreadable, match="풀었을 때 너무 큽니다"):
        read(path, Limits(max_unzipped=MB // 2))


def test_HWPX_앞쪽의_큰_글자_문단을_제목으로_알아본다(tmp_path):
    xml = section(hp("출장 규정", shape=1), hp(BODY, shape=0))
    path = write_hwpx(tmp_path / "a.hwpx", [xml], head=header(1000, 2000))
    assert text_of(path) == f"# 출장 규정\n{BODY.strip()}"


def test_HWPX_문단의_크기는_글자를_가장_많이_차지한_글자_모양이다(tmp_path):
    xml = section(hp_runs((1, "큰"), (0, BODY)), hp("규정", shape=1))
    path = write_hwpx(tmp_path / "a.hwpx", [xml], head=header(1000, 2000))
    assert text_of(path) == f"# 규정\n큰{BODY.strip()}"


def test_HWPX_제목과_본문_크기는_앞쪽_글_문단만_보고_정한다(tmp_path):
    front = [hp("출장 규정", shape=1)] + [hp(""), hp("짧은 본문", shape=0)] * (
        hwp.TITLE_BLOCKS - 1
    )
    late = [hp("뒤쪽의 큰 글자 " * 5, shape=1)] * 30
    path = write_hwpx(tmp_path / "a.hwpx", [section(*front, *late)], head=header(1000, 2000))
    assert text_of(path).startswith("# 출장 규정\n짧은 본문")


def test_HWPX_개체_안의_같은_글도_제목_앞의_글로_센다(tmp_path):
    box = f"<hp:drawText>{sub_list(hp('적용 대상', shape=0))}</hp:drawText>"
    xml = section(hp("", box), hp(BODY, shape=0), hp("적용 대상", shape=1))
    path = write_hwpx(tmp_path / "a.hwpx", [xml], head=header(1000, 2000))
    assert text_of(path) == f"# 적용 대상\n적용 대상\n\n{BODY.strip()}"


def test_HWPX_제목은_첫_구역에서만_찾는다(tmp_path):
    second = section(hp("둘째 구역 큰 글자", shape=1), hp(BODY, shape=0))
    sections = [section(hp("본문", shape=0)), second]
    path = write_hwpx(tmp_path / "a.hwpx", sections, head=header(1000, 2000))
    assert not text_of(path).startswith("#")


def test_HWPX_글자_모양이_없거나_크기를_읽지_못하면_제목_없이_읽는다(tmp_path):
    xml = section(hp("출장 규정", shape=1), hp(BODY, shape=0))
    broken = header(1000, 2000).replace('height="2000"', 'height="큼"')
    for head in (header(1000), broken):
        path = write_hwpx(tmp_path / "a.hwpx", [xml], head=head)
        assert text_of(path) == f"출장 규정\n\n{BODY.strip()}"
