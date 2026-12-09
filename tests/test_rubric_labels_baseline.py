"""저장된 52건 라벨에 규칙을 다시 적용해 기준선이 그대로인지 확인한다 — LLM 호출 없음.

평가 자료는 레포에 커밋하지 않는다(소유자 결정). 작업 트리에 없으면
`git show docs/eval-evidence:<경로>`로 읽고, 그것도 없으면(CI) 깔끔하게 skip한다.

주의 — 설계 문서의 "통과 일치 36/52"는 *통과 건수*가 아니라 judge 관찰값과 사람 라벨의
*일치 건수*다. 그 수치는 커밋되지 않은 judge 실행 결과 파일이 있어야 재현된다.
이 테스트가 고정하는 것은 이 파일만으로 재현되는 값, 즉 사람 라벨에 규칙을 적용한 통과 건수다.
"""
import json
import subprocess

import pytest

from app.domain import rubric

LABELS_PATH = "data/eval/retrieval_loop/rubric_labels.json"
EVIDENCE_REF = f"docs/eval-evidence:{LABELS_PATH}"

# 사람 라벨 52건에 규칙을 그대로 적용한 통과 건수. 규칙 2는 요구 차원을 네 개 다 요구했을 때.
# (52건에는 required_dims 기록이 없다 — 네 차원 모두 요구한 경우로 본다.)
RULE1_PASSES = 28
RULE2_PASSES_ALL_DIMS = 1
TOTAL_CASES = 52


def _load_cases():
    from app.core.paths import PROJECT_ROOT
    path = PROJECT_ROOT / LABELS_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["cases"]
    try:
        out = subprocess.run(["git", "show", EVIDENCE_REF], cwd=PROJECT_ROOT,
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"평가 라벨이 없다 ({LABELS_PATH} 또는 {EVIDENCE_REF}) — 자료는 커밋하지 않는다")
    return json.loads(out)["cases"]


@pytest.fixture(scope="module")
def cases():
    return _load_cases()


def _passes(cases, rule_version, dims):
    """라벨 기준: 건너뜀은 미통과, 나머지는 규칙대로."""
    return sum(1 for c in cases
               if c["verdict"] != "skip" and rubric.is_passed(rule_version, c["depth"], dims))


def test_rule1_reproduces_stored_baseline(cases):
    assert len(cases) == TOTAL_CASES
    assert _passes(cases, 1, None) == RULE1_PASSES


def test_rule2_on_the_same_observations(cases):
    """같은 관찰값에 규칙만 바꿔도 재판정된다 — 네 차원을 다 요구하면 통과가 1건으로 줄어든다."""
    assert _passes(cases, 2, rubric.DIMS) == RULE2_PASSES_ALL_DIMS
    assert _passes(cases, 2, rubric.DEFAULT_REQUIRED_DIMS) == 11  # 정의·원리만 요구했을 때
