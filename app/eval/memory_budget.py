"""메모리 예산 — 16GB 맥에서 무엇이 얼마를 쓰고 얼마가 남는지.

레이턴시와 같은 이유로 필요하다: 나중에 로컬 LLM을 붙이거나 임베딩 모델을 바꿀 때
"들어가느냐"를 감이 아니라 실측으로 판단해야 한다. 이 모듈은 한 번의 기준선 실행 동안
세 지점에서 상주 메모리(RSS)를 재고, 남는 용량을 표로 만든다.

- **앱 유휴**: 앱을 import한 직후, 모델은 아직 안 올라간 상태
- **임베딩 + 리랭커**: 그래프를 빌드해 두 모델이 올라간 뒤의 증가분
- **피크**: 시나리오까지 돌린 뒤의 프로세스 생애 최대치

**예산은 피크로 잡는다.** 같은 기계에서 5회 반복했을 때 로드 후 상주값은 176~1,309 MB로
7배 흔들렸지만 로드 중 피크는 1,457~1,571 MB로 ±4% 안에 들어왔다. safetensors가 mmap으로
올라가서 어느 페이지가 상주로 잡히는지가 페이지 캐시 상태에 달려 있기 때문이다 — 상주값
한 번 재서 예산을 세우면 7배 틀릴 수 있다. 피크가 재현되는 쪽이므로 그걸 쓴다.

로컬 LLM 줄은 비어 있다 — 아직 로컬 모델을 붙이지 않았다. 붙이면 그 줄이 채워지고
남는 용량에서 빠진다.

psutil은 dev 의존성이다(배포 이미지는 `--no-dev`로 빌드되므로 들어가지 않는다).
그래서 import는 함수 안에서 한다 — 앱 런타임이 이 모듈을 건드리지 않게.
"""
import json
import resource
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.core import catalog

SUITE = "memory"
MB = 1024 * 1024

# ru_maxrss 단위가 플랫폼마다 다르다 — macOS는 바이트, 리눅스는 KiB.
# 이걸 틀리면 피크가 1024배로 어긋나 예산 표가 조용히 거짓이 된다.
_MAXRSS_TO_BYTES = 1 if sys.platform == "darwin" else 1024


def _rss() -> int:
    import psutil
    return psutil.Process().memory_info().rss


def _machine() -> tuple[int, int]:
    import psutil
    vm = psutil.virtual_memory()
    return vm.total, vm.available


def _peak_rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _MAXRSS_TO_BYTES


@dataclass
class Sample:
    """한 번의 실행에서 모은 측정값. 바이트 단위."""
    total: int
    available: int
    app_idle: int
    models_loaded: int | None = None
    # 모델 로드 직후의 생애 최대치. 최종 피크와 따로 재는 이유: ru_maxrss는 생애
    # 최대치라, 로드 중 한순간 튀었다가 가라앉은 양이 "실행 중 피크"로 잘못 읽힌다.
    # 두 값을 비교하면 피크가 로드 순간의 일시적 사용인지 실행 중 증가인지 갈린다.
    peak_after_models: int | None = None
    peak: int | None = None
    notes: list[str] = field(default_factory=list)


def measure_app_idle() -> Sample:
    """모델이 올라가기 전에 기계 전체와 앱 RSS를 같은 시점에 잰다.

    같은 시점이어야 하는 이유: `available`은 이미 우리 프로세스가 쓰는 만큼을 빼고
    나온 값이라, 'OS와 다른 앱' 몫을 구하려면 바로 그 순간의 우리 RSS를 다시 빼야 한다.
    시점이 어긋나면 모델 메모리가 OS 몫에 섞여 들어간다.
    """
    total, available = _machine()
    return Sample(total=total, available=available, app_idle=_rss())


def measure_models_loaded(sample: Sample) -> Sample:
    sample.models_loaded = _rss()
    sample.peak_after_models = _peak_rss()
    return sample


def finish(sample: Sample) -> Sample:
    sample.peak = _peak_rss()
    return sample


def budget(sample: Sample) -> dict:
    """예산 표의 숫자. 순수 산수라 측정 없이도 검사된다.

    `remaining`은 '피크일 때 남는 용량'이다 — 평균이 아니라 최악에서 남는 양이
    로컬 모델이 들어갈지를 결정한다.
    """
    app_idle = sample.app_idle
    models = (sample.models_loaded - app_idle) if sample.models_loaded is not None else None
    peak = sample.peak if sample.peak is not None else sample.models_loaded or app_idle
    # available은 우리 프로세스 사용량을 이미 뺀 값이므로, 그 시점의 우리 RSS를 돌려놔야
    # 'OS와 다른 앱'만 남는다.
    os_other = sample.total - sample.available - app_idle
    return {
        "total": sample.total,
        "os_other": os_other,
        "app_idle": app_idle,
        "models": models,
        "peak": peak,
        "peak_after_models": sample.peak_after_models,
        # 피크가 모델 로드 순간에 이미 찍혀 있었다면, 그 피크는 시나리오 실행이 쓴 게
        # 아니라 로드 중 일시적으로 튄 양이다. 예산을 읽는 쪽에 이 구분이 필요하다.
        "peak_is_load_transient": (
            sample.peak_after_models is not None and peak is not None
            and sample.peak_after_models >= peak
        ),
        "local_llm": None,  # 아직 로컬 모델을 붙이지 않았다
        "remaining": sample.total - os_other - peak,
        "notes": list(sample.notes),
    }


def _mb(value: int | None) -> str:
    return "—" if value is None else f"{value / MB:,.0f}"


def format_budget_table(data: dict) -> str:
    rows = [
        ("OS · 다른 앱 (실행 시점 실측)", data["os_other"]),
        ("앱 (유휴, 모델 로드 전)", data["app_idle"]),
        ("임베딩 + 리랭커 (증가분)", data["models"]),
        ("피크 (프로세스 생애 최대)", data["peak"]),
        ("로컬 LLM", data["local_llm"]),
        ("**남는 용량 (피크 기준)**", data["remaining"]),
    ]
    lines = [
        f"기계 전체: {_mb(data['total'])} MB",
        "",
        "| 항목 | MB |",
        "|---|---:|",
    ]
    lines += [f"| {label} | {_mb(value)} |" for label, value in rows]
    lines += [
        "",
        "로컬 LLM 줄은 비어 있다 — 아직 로컬 모델을 붙이지 않았다.",
        "'피크'는 앱·모델을 포함한 프로세스 생애 최대치이므로 위 두 줄과 겹친다"
        " (더하지 말 것).",
    ]
    if data.get("peak_is_load_transient"):
        lines.append(
            "피크는 모델 로드 시점에 이미 찍혔다 — 시나리오 실행이 아니라 모델을 올리는"
            " 동안 쓴 양이다. 예산은 이 피크로 잡아야 한다: 로드 후 상주값은 같은 기계에서"
            " 반복해도 7배까지 흔들리는데(mmap된 가중치의 페이지 상주 여부가 페이지 캐시"
            " 상태에 달려 있다) 피크는 ±4% 안에서 재현된다."
        )
    return "\n".join(lines)


def record(data: dict, *, git_sha=None, prompt_hash=None, model=None,
           rule_version=None, profile="cloud") -> int:
    """`eval_runs`에 suite='memory' 형제 행 1행. 레이턴시 행과 같은 실행에서 나오므로
    git_sha·prompt_hash를 같이 받아 둘을 짝지을 수 있게 한다."""
    with catalog._connect() as conn:
        cursor = conn.execute(
            "INSERT INTO eval_runs (suite, git_sha, prompt_hash, model, quant, rule_version,"
            " profile, metrics_json, created_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
            (SUITE, git_sha, prompt_hash, model, rule_version, profile,
             json.dumps(data, ensure_ascii=False),
             datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid
