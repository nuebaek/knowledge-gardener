"""고정 시나리오 레이턴시 기준선.

계측(`node_spans` · `llm_calls`)은 턴이 돌 때마다 행을 쌓지만, 그 행만으로는 "느려졌다"를
말할 수 없다 — 매번 다른 질문, 다른 턴 수로 재면 숫자를 비교할 수 없기 때문이다. 이 모듈은
**고정된 시나리오를 고정된 횟수로** 돌려 그 비교 기준선을 만든다. 이후의 모든 최적화는 같은
시나리오 · 같은 기계에서 median과 p95로 대조한다.

쓰는 법:

    python -m app.eval.turn_baseline --repeats 2     # 실제 실행 (API 키 필요)
    python -m app.eval.turn_baseline --dry-run       # 호출 수만 계산하고 끝

무료 OpenRouter 등급은 하루 50회 · 분당 20회다. 기본 설정은 그 한참 아래로 잡혀 있고,
시작 전에 예상 호출 수를 찍고 `--max-calls`(기본 40)를 넘으면 아예 시작하지 않는다.
"""
import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from app.core import catalog, telemetry

SUITE = "latency"
PROFILE = "cloud"

# 분당 20회 제한 대비 턴 사이 간격. 한 턴이 최대 2회를 부르므로 4초면 분당 30회 꼴이 되는데,
# 턴 자체가 수 초씩 걸려서 실측 간격은 이보다 훨씬 넓다. 측정값에는 영향이 없다 —
# 이 sleep은 converse() 밖에서 돈다.
DEFAULT_PACE_S = 4.0


# ---------------- 시나리오 ----------------

@dataclass(frozen=True)
class Turn:
    message: str
    selected_topics: tuple[str, ...] | None = None
    mode: str = "recall"   # 이 시나리오들은 모두 인출 세션이다


@dataclass(frozen=True)
class Scenario:
    name: str
    turns: tuple[Turn, ...]
    # 이 시나리오 1회가 부르는 LLM 호출 수의 **상한**(judge·폴백 포함). 평균이 아니라
    # 상한인 이유: 이 숫자로 무료 등급 한도를 넘을지 판단하므로, 적게 잡으면 한도를 모르고
    # 넘는다. 꼬리질문이 몇 번 붙는지는 판정 결과에 따라 달라지므로 최악을 적는다.
    # test_turn_baseline.py가 가짜 LLM 실행이 이 상한을 넘지 않는지 확인한다.
    budget_calls: int

    def __len__(self) -> int:
        return len(self.turns)


# 주제는 이 저장소에 이미 들어있는 공개 학습 노트(data/processed)에서 골랐다.
# 평가용 비공개 데이터의 문장은 쓰지 않는다 — 기준선은 공개 자료만으로 재현돼야 한다.
SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="single_topic",
        turns=(
            Turn("오늘 역전파 공부했어"),
            Turn("역전파로 시작할게", selected_topics=("역전파",)),
            Turn(
                "역전파는 손실에서 시작해서 연쇄법칙으로 각 층의 기울기를 뒤쪽부터 구하는 거야. "
                "각 노드에서 들어온 기울기에 그 노드의 국소 기울기를 곱해서 앞으로 넘기고, "
                "그래서 층이 깊어도 파라미터마다 손실에 대한 기울기를 한 번의 역방향 통과로 얻는다."
            ),
        ),
        budget_calls=5,
    ),
    Scenario(
        name="followup_then_pass",
        turns=(
            Turn("오늘 합성곱 신경망 공부했어"),
            Turn("합성곱 신경망으로 할게", selected_topics=("합성곱 신경망",)),
            Turn("합성곱은 필터를 이미지에 훑는 거야"),  # 얕은 설명 → 꼬리질문을 유도
            Turn(
                "필터 가중치를 위치마다 공유해서 입력 위를 이동하며 곱하고 더하는데, "
                "그래서 공간 구조가 유지되고 파라미터 수가 완전연결층보다 훨씬 적어진다. "
                "완전연결층은 모든 입력을 각각 다른 가중치로 잇는다는 점이 다르다."
            ),
        ),
        budget_calls=7,
    ),
)


def expected_calls(scenarios, repeats: int) -> int:
    """상한의 합 — 시작 전에 찍고 --max-calls와 비교하는 숫자."""
    return sum(s.budget_calls for s in scenarios) * repeats


# ---------------- 지표 ----------------

def _pct(values: list[float], q: float) -> float:
    """최근접 순위 백분위. n이 작을 때(기본 설정은 시나리오당 2회) p95는 사실상 최댓값이고,
    그게 맞다 — 표본이 적다는 사실을 평균으로 감추지 않는다."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(values) -> dict | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "p50": _pct(values, 0.50),
        "p95": _pct(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def compute_metrics(turn_ms: dict, node_rows, call_rows, *, failed_turns: int = 0) -> dict:
    """`turn_ms`(turn_id → 벽시계 ms) · `node_spans` 행 · `llm_calls` 행에서 지표를 만든다.

    턴 전체 지연을 node_spans 합이 아니라 러너가 잰 벽시계로 쓰는 이유: agent의 도구 안에서
    RAG 그래프가 중첩 실행되므로(tools 스팬이 retrieve·generate 스팬을 품는다) 스팬을 더하면
    같은 시간을 두 번 센다.

    `turn_ms`에는 성공한 턴만 들어온다. 실패 수를 `failed_turns`로 따로 받아 지표에 남기는
    이유: 이게 없으면 "턴 14개 중 12개가 터진 실행"과 "전부 성공한 빠른 실행"이 같은
    metrics_json으로 보인다.
    """
    by_node: dict[str, list] = {}
    for row in node_rows:
        by_node.setdefault(row["node"], []).append(row["latency_ms"])

    calls = list(call_rows)
    schema_rows = [c for c in calls if c["schema_ok"] is not None]
    return {
        "total_turns": len(turn_ms) + failed_turns,
        "failed_turns": failed_turns,
        "turn_ms": summarize(turn_ms.values()),
        "node_ms": {node: summarize(v) for node, v in sorted(by_node.items())},
        "llm": {
            "calls": len(calls),
            "latency_ms": summarize([c["latency_ms"] for c in calls]),
            "fallback_rate": round(
                sum(1 for c in calls if c["fallback_from"]) / len(calls), 4
            ) if calls else None,
            "error_kind_counts": dict(
                sorted(Counter(c["error_kind"] for c in calls if c["error_kind"]).items())
            ),
            "schema_ok_rate": round(
                sum(1 for c in schema_rows if c["schema_ok"] == 1) / len(schema_rows), 4
            ) if schema_rows else None,
        },
    }


# ---------------- 실행 ----------------

def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:
        return None


def prompt_fingerprint() -> str:
    """이 경로가 쓰는 프롬프트 전체의 해시. 프롬프트가 바뀌면 기준선도 갈린다는 걸
    행 하나로 알 수 있게 남긴다."""
    from app.rag import prompts

    parts = []
    # 인출 질문은 코드 템플릿이라 프롬프트가 없다 — 질문 문장이 바뀌면 rubric.py가 바뀌고,
    # 그건 git sha로 잡힌다(프롬프트 해시의 일이 아니다).
    for name in ("TURN_PROMPT", "TOPIC_EXTRACT_PROMPT"):
        parts.append(f"{name}={getattr(prompts, name, '')!r}")
    return telemetry.prompt_hash("\n".join(parts))


def run_scenarios(graph, scenarios, repeats: int, *, pace_s: float = 0.0,
                  thread_prefix: str | None = None) -> tuple[str, dict, int]:
    """시나리오를 돌리고 (thread_prefix, turn_id → 벽시계 ms, 실패한 턴 수)를 돌려준다.

    thread_id에 실행마다 다른 접두사를 붙이는 이유: 같은 DB에 과거 실행과 실사용 턴이
    섞여 있으므로, 이 실행이 만든 행만 골라내려면 이름으로 구분해야 한다.

    **실패한 턴의 시간은 turn_ms에 넣지 않는다.** 터진 턴은 보통 가장 빨리 끝나는데
    (모든 모델이 429를 던지면 왕복 없이 즉시 돌아온다) 그 시간을 섞으면 p50이 끌려
    내려가 기준선이 실제보다 빨라 보인다. 대신 실패 수를 따로 세서 지표에 남긴다 —
    실패를 조용히 버리면 "빠른 기준선"과 "대부분 실패한 기준선"이 구분되지 않는다.
    """
    prefix = thread_prefix or f"baseline-{uuid.uuid4().hex[:8]}"
    from app.services.rag_service import converse

    turn_ms: dict[str, int] = {}
    failed_turns = 0
    for rep in range(repeats):
        for scenario in scenarios:
            thread_id = f"{prefix}-{scenario.name}-r{rep}"
            for index, turn in enumerate(scenario.turns):
                turn_id = telemetry.new_turn_id()
                selected = list(turn.selected_topics) if turn.selected_topics else None
                start = time.perf_counter()
                try:
                    converse(graph, turn.message, thread_id, selected, turn_id=turn_id, mode=turn.mode)
                except Exception as exc:  # 한 턴이 죽어도 남은 시나리오는 계속 재야 한다
                    failed_turns += 1
                    print(f"  ! {scenario.name} r{rep} 턴{index + 1} 실패 "
                          f"({round((time.perf_counter() - start) * 1000)}ms, 지표에서 제외): "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
                else:
                    turn_ms[turn_id] = round((time.perf_counter() - start) * 1000)
                if pace_s:
                    time.sleep(pace_s)
            print(f"  · {thread_id} ({len(scenario)}턴)")
    return prefix, turn_ms, failed_turns


def fetch_rows(prefix: str, turn_ids) -> tuple[list, list]:
    """이 실행이 만든 행만 가져온다. node_spans는 turn_id로, llm_calls는 thread_id로
    고르는데, llm_calls에는 turn_id 컬럼이 없기 때문이다(계측이 그렇게 들어왔다)."""
    ids = list(turn_ids)
    with catalog._connect() as conn:
        nodes = conn.execute(
            f"SELECT node, latency_ms, turn_id FROM node_spans"
            f" WHERE turn_id IN ({','.join('?' * len(ids))})", ids,
        ).fetchall() if ids else []
        calls = conn.execute(
            "SELECT node, latency_ms, fallback_from, error_kind, schema_ok"
            " FROM llm_calls WHERE thread_id LIKE ?", (f"{prefix}-%",),
        ).fetchall()
    return list(nodes), list(calls)


def record_eval_run(suite: str, metrics: dict, *, model: str | None,
                    rule_version: int, profile: str = PROFILE) -> int:
    """`eval_runs`에 1행. 여기서는 예외를 잡지 않는다 — 계측(곁가지)과 달리 이 행 자체가
    실행의 산출물이라, 못 썼으면 조용히 넘어가는 게 아니라 실패해야 한다."""
    with catalog._connect() as conn:
        cursor = conn.execute(
            "INSERT INTO eval_runs (suite, git_sha, prompt_hash, model, quant, rule_version,"
            " profile, metrics_json, created_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
            (suite, _git_sha(), prompt_fingerprint(), model, rule_version, profile,
             json.dumps(metrics, ensure_ascii=False), datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid


# ---------------- 출력 ----------------

def format_latency_table(metrics: dict) -> str:
    failed = metrics["failed_turns"]
    lines = [
        f"턴 {metrics['total_turns']}개 중 성공 {metrics['total_turns'] - failed}개"
        f" · 실패 {failed}개" + (" (실패 턴은 아래 지연 지표에서 제외)" if failed else ""),
        "",
        "| 구간 | n | p50 (ms) | p95 (ms) |", "|---|---:|---:|---:|",
    ]
    turn = metrics["turn_ms"]
    if turn:
        lines.append(f"| **턴 전체** | {turn['n']} | {turn['p50']} | {turn['p95']} |")
    for node, stat in metrics["node_ms"].items():
        lines.append(f"| {node} | {stat['n']} | {stat['p50']} | {stat['p95']} |")
    llm = metrics["llm"]
    if llm["latency_ms"]:
        lines.append(f"| LLM 호출 1건 | {llm['latency_ms']['n']} |"
                     f" {llm['latency_ms']['p50']} | {llm['latency_ms']['p95']} |")
    lines += [
        "",
        f"LLM 호출 {llm['calls']}건 · 폴백률 {llm['fallback_rate']}"
        f" · schema_ok률 {llm['schema_ok_rate']}"
        f" · 에러 {llm['error_kind_counts'] or '없음'}",
    ]
    return "\n".join(lines)


# ---------------- CLI ----------------

def _build_graph():
    from app.rag.graph import build_agent_graph
    return build_agent_graph()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="고정 시나리오 레이턴시 기준선")
    parser.add_argument("--repeats", type=int, default=2, help="시나리오당 반복 횟수 (기본 2)")
    parser.add_argument("--max-calls", type=int, default=40,
                        help="예상 LLM 호출 수 상한. 넘으면 시작하지 않는다 (기본 40)")
    parser.add_argument("--pace", type=float, default=DEFAULT_PACE_S,
                        help=f"턴 사이 간격(초). 분당 호출 제한 대비 (기본 {DEFAULT_PACE_S})")
    parser.add_argument("--dry-run", action="store_true", help="예상 호출 수만 찍고 끝낸다")
    parser.add_argument("--no-memory", action="store_true",
                        help="메모리 예산 측정을 건너뛴다 (psutil이 없을 때)")
    args = parser.parse_args(argv)

    planned = expected_calls(SCENARIOS, args.repeats)
    print(f"시나리오 {len(SCENARIOS)}개 × {args.repeats}회 "
          f"= 턴 {sum(len(s) for s in SCENARIOS) * args.repeats}개, "
          f"예상 LLM 호출 {planned}건 (judge·폴백 포함)")
    print("무료 등급 한도: 하루 50건 · 분당 20건")
    if planned > args.max_calls:
        print(f"중단: 예상 호출 {planned}건이 상한 {args.max_calls}건을 넘는다. "
              f"--repeats를 줄이거나 --max-calls를 올려라.", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0

    from app.domain.rubric import DEFAULT_RULE_VERSION
    from app.rag.chain import _model_name, build_llm

    # 메모리는 모델이 올라가기 전에 먼저 재야 한다 — 그래프를 빌드한 뒤에 재면
    # 앱 유휴 몫과 모델 몫을 가를 수 없다.
    sample = None
    if not args.no_memory:
        from app.eval import memory_budget
        try:
            sample = memory_budget.measure_app_idle()
        except ImportError:
            print("psutil이 없어 메모리 측정을 건너뛴다 (uv sync로 dev 의존성 설치)",
                  file=sys.stderr)

    print("그래프 빌드 중 (임베딩 · 리랭커 로드)...")
    graph = _build_graph()
    if sample is not None:
        memory_budget.measure_models_loaded(sample)

    print("실행 시작")
    prefix, turn_ms, failed_turns = run_scenarios(graph, SCENARIOS, args.repeats,
                                                  pace_s=args.pace)
    nodes, calls = fetch_rows(prefix, turn_ms)
    metrics = compute_metrics(turn_ms, nodes, calls, failed_turns=failed_turns)
    model = _model_name(build_llm())
    run_id = record_eval_run(SUITE, metrics, model=model, rule_version=DEFAULT_RULE_VERSION)

    print(f"\n## 레이턴시 기준선 (eval_runs id={run_id})\n")
    print(format_latency_table(metrics))

    if sample is not None:
        data = memory_budget.budget(memory_budget.finish(sample))
        mem_id = memory_budget.record(data, git_sha=_git_sha(),
                                      prompt_hash=prompt_fingerprint(), model=model,
                                      rule_version=DEFAULT_RULE_VERSION)
        print(f"\n## 메모리 예산 (eval_runs id={mem_id})\n")
        print(memory_budget.format_budget_table(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
