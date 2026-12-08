"""가드레일: 비밀값 탐지와 결과 길이 제한. 예시 값은 형식만 흉내 낸 가짜다."""

import pytest

from playground.guardrails import clip, find_secret, redact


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
