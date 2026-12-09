"""메모리 예산 테스트.

예산 산수(budget·format_budget_table)는 순수 함수라 실측 없이 고정 숫자로 검사한다.
실제 샘플링(psutil·ru_maxrss)은 플랫폼에 따라 값이 다르므로 "말이 되는 범위인지"만 본다.
"""
import json
import sys

import pytest

from app.core import catalog
from app.eval import memory_budget as mb

GB = 1024 ** 3


def _sample(**kwargs):
    base = {
        "total": 16 * GB,
        "available": 8 * GB,
        "app_idle": 300 * mb.MB,
        "models_loaded": 1300 * mb.MB,
        "peak_after_models": 1400 * mb.MB,
        "peak": 1800 * mb.MB,
    }
    return mb.Sample(**{**base, **kwargs})


# ---------------- 예산 산수 ----------------

def test_os_other_excludes_our_own_process():
    """available은 우리 프로세스 사용량을 이미 뺀 값이다. 그 시점의 우리 RSS를 돌려놓지
    않으면 앱 메모리가 'OS와 다른 앱' 몫에 섞여 두 번 세어진다."""
    data = mb.budget(_sample())

    # total 16 - available 8 = 8GB가 '쓰이는 중'이고, 그중 300MB는 우리 몫이다
    assert data["os_other"] == 8 * GB - 300 * mb.MB


def test_models_is_a_delta_not_an_absolute():
    data = mb.budget(_sample())
    assert data["models"] == 1000 * mb.MB  # 1300 - 300


def test_remaining_is_measured_against_peak_not_idle():
    data = mb.budget(_sample())
    assert data["remaining"] == 16 * GB - data["os_other"] - 1800 * mb.MB


def test_remaining_shrinks_as_peak_grows():
    small = mb.budget(_sample(peak=1000 * mb.MB))["remaining"]
    large = mb.budget(_sample(peak=4000 * mb.MB))["remaining"]
    assert large == small - 3000 * mb.MB


def test_local_llm_line_is_empty_until_a_model_is_attached():
    assert mb.budget(_sample())["local_llm"] is None


def test_budget_without_model_load_falls_back_to_app_idle():
    data = mb.budget(_sample(models_loaded=None, peak=None))
    assert data["models"] is None
    assert data["peak"] == 300 * mb.MB


def test_budget_without_peak_uses_models_loaded():
    data = mb.budget(_sample(peak=None))
    assert data["peak"] == 1300 * mb.MB


def test_peak_flagged_as_load_transient_when_it_predates_the_run():
    """로드 직후 피크가 최종 피크와 같으면, 그 피크는 실행이 쓴 게 아니라 로드 중
    일시적으로 튄 양이다 — 상주 사용량으로 읽으면 예산이 거짓으로 빡빡해진다."""
    data = mb.budget(_sample(peak_after_models=1800 * mb.MB, peak=1800 * mb.MB))
    assert data["peak_is_load_transient"] is True


def test_peak_not_a_transient_when_the_run_grew_past_it():
    data = mb.budget(_sample(peak_after_models=1000 * mb.MB, peak=1800 * mb.MB))
    assert data["peak_is_load_transient"] is False


def test_transient_flag_is_false_without_a_load_measurement():
    assert mb.budget(_sample(peak_after_models=None))["peak_is_load_transient"] is False


# ---------------- 표 ----------------

def test_table_has_every_budget_line():
    table = mb.format_budget_table(mb.budget(_sample()))

    for label in ("OS · 다른 앱", "앱 (유휴", "임베딩 + 리랭커", "피크 (프로세스 생애 최대)",
                  "로컬 LLM", "남는 용량"):
        assert label in table


def test_table_renders_missing_values_as_dash():
    table = mb.format_budget_table(mb.budget(_sample()))
    # 로컬 LLM은 아직 없으므로 숫자가 아니라 — 로 나와야 한다
    assert "| 로컬 LLM | — |" in table


def test_table_says_peak_overlaps_the_rows_above():
    # 피크는 앱·모델을 포함한 값이라, 읽는 사람이 더해버리면 예산이 거짓으로 줄어든다
    assert "더하지 말 것" in mb.format_budget_table(mb.budget(_sample()))


def test_table_explains_a_load_transient_peak():
    data = mb.budget(_sample(peak_after_models=1800 * mb.MB, peak=1800 * mb.MB))
    assert "모델 로드 시점에 이미 찍혔다" in mb.format_budget_table(data)


def test_table_omits_transient_note_when_run_grew():
    data = mb.budget(_sample(peak_after_models=1000 * mb.MB, peak=1800 * mb.MB))
    assert "모델 로드 시점에 이미 찍혔다" not in mb.format_budget_table(data)


def test_table_warns_local_llm_not_attached():
    assert "아직 로컬 모델을 붙이지 않았다" in mb.format_budget_table(mb.budget(_sample()))


# ---------------- 기록 ----------------

def test_record_writes_a_sibling_memory_row():
    row_id = mb.record(mb.budget(_sample()), git_sha="abc1234",
                       prompt_hash="0123456789abcdef", model="m", rule_version=1)

    with catalog._connect() as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (row_id,)).fetchone()
    assert row["suite"] == "memory"
    assert row["profile"] == "cloud"
    assert row["quant"] is None
    assert row["git_sha"] == "abc1234"
    assert json.loads(row["metrics_json"])["remaining"] > 0


# ---------------- 실측 ----------------

def test_maxrss_unit_matches_this_platform():
    """ru_maxrss 단위는 macOS가 바이트, 리눅스가 KiB다. 틀리면 피크가 1024배 어긋난다."""
    assert mb._MAXRSS_TO_BYTES == (1 if sys.platform == "darwin" else 1024)


def test_peak_is_at_least_current_rss():
    psutil = pytest.importorskip("psutil")
    assert mb._peak_rss() >= mb._rss() * 0.9  # 피크는 생애 최대치이므로 현재보다 작지 않다


def test_measure_app_idle_returns_sane_numbers():
    pytest.importorskip("psutil")
    sample = mb.measure_app_idle()

    assert sample.total > sample.available > 0
    assert 0 < sample.app_idle < sample.total
    assert mb.budget(sample)["models"] is None  # 아직 모델을 안 올렸다


def test_measure_models_loaded_records_a_second_point():
    pytest.importorskip("psutil")
    sample = mb.measure_models_loaded(mb.measure_app_idle())

    assert sample.models_loaded is not None
    assert mb.budget(mb.finish(sample))["peak"] > 0
