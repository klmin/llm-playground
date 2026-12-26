"""가드레일: 비밀값 탐지와 결과 길이 제한. 예시 값은 형식만 흉내 낸 가짜다."""

import pytest

from playground.guardrails import Unfencer, clip, fence, find_secret, redact, unfence


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("키는 sk-ant-api03-" + "a" * 30, "Anthropic API 키"),
        ("AIza" + "B" * 35, "Google API 키"),
        ("token ghp_" + "c" * 36, "GitHub 토큰"),
        ("AKIA" + "D" * 16, "AWS 액세스 키"),
        ("-----BEGIN RSA PRIVATE KEY-----", "개인 키"),
    ],
)
def test_흔한_비밀값_형식을_찾는다(text, kind):
    assert find_secret(text) == kind


@pytest.mark.parametrize("text", ["VPN이 끊겨요", "sk-short", "task-ant 작업", ""])
def test_평범한_글은_통과한다(text):
    assert find_secret(text) is None


def test_비밀값만_가리고_나머지는_남긴다():
    key = "sk-ant-api03-" + "a" * 30
    text = (
        f"401 for key {key}; headers={{'x-api-key': 'abc123'}}, Authorization: Bearer tok.en-1234"
    )
    out = redact(text)
    assert key not in out and "abc123" not in out and "tok.en-1234" not in out
    assert out.startswith("401 for key [가림: Anthropic API 키]")
    assert "Authorization: [가림: Bearer 토큰]" in out
    assert redact("Authorization: Basic dXNlcjpwYXNz") == "[가림: 인증 헤더 값]"
    assert redact("VPN이 끊겨요") == "VPN이 끊겨요"


def test_길면_자르고_얼마나_잘랐는지_적는다():
    assert clip("짧다", 10) == "짧다"
    clipped = clip("가" * 15, 10)
    assert clipped.startswith("가" * 10)
    assert "5자를 잘랐습니다" in clipped


ANSWER = f"연차는 15일입니다.\n{fence('출처: leave.md', 'search_docs')} 1 < 2 <자"


def test_모델이_답에_옮겨_적은_자료_태그만_지운다():
    assert unfence(ANSWER) == "연차는 15일입니다.\n\n출처: leave.md\n 1 < 2 <자"
    assert unfence("<자료>인용</자료> <자료실> <b>") == "인용 <자료실> <b>"


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_스트리밍_조각_사이에서_나뉜_태그도_지우고_나머지는_다_내보낸다(size):
    unfencer = Unfencer()
    pieces = [unfencer.feed(ANSWER[i : i + size]) for i in range(0, len(ANSWER), size)]
    assert "".join([*pieces, unfencer.close()]) == unfence(ANSWER)
    assert not any("<자료" in piece for piece in pieces)


def test_태그가_될_수_없는_글은_기다리지_않고_내보낸다():
    unfencer = Unfencer()
    assert [unfencer.feed(text) for text in ("a <", "b ", "<자료", "실> ")] == [
        "a ",
        "<b ",
        "",
        "<자료실> ",
    ]
    assert unfencer.feed("<자료 " + "가" * 200) != ""  # 닫히지 않는 태그를 끝없이 붙들지 않는다
