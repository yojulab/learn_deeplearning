"""Ch01 L2-02: 텐서 입력/가중치/출력 차원 불일치 자동 검증(DimensionMismatchError) 모듈."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# 스크립트 직접 실행 시에도 저장소 루트의 shared 패키지를 임포트하도록 sys.path 등록
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.config import DEFAULT_SEED, OUTPUT_DIR, ensure_output_dirs
from shared.utils import get_logger, set_seed, timer

logger = get_logger("ch01.shape_validator")


class DimensionMismatchError(ValueError):
    """선형 계층의 입력·가중치·편향·출력 차원이 맞지 않을 때 발생하는 예외."""

    def __init__(
        self,
        layer_name: str,
        expected: str,
        actual: str,
        hint: str = "",
    ) -> None:
        self.layer_name = layer_name
        self.expected = expected
        self.actual = actual
        self.hint = hint
        msg = f"[{layer_name}] Dimension mismatch: expected {expected}, got {actual}."
        if hint:
            msg += f" Hint: {hint}"
        super().__init__(msg)


def validate_linear_shapes(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    layer_name: str = "Linear",
) -> tuple[tuple[int, int], tuple[int, int]]:
    """선형 변환 `x @ weight + bias` 수행 전후 텐서 차원을 검증합니다.

    Returns:
        (input_shape, output_shape) 튜플.
    """
    if x.ndim == 1:
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected="2D batch tensor (B, D_in)",
            actual=str(x.shape),
            hint="단일 샘플은 x[np.newaxis, :]로 배치 축을 추가하세요.",
        )
    if x.ndim == 4:
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected="2D flattened tensor (B, C*H*W)",
            actual=str(x.shape),
            hint="이미지 텐서는 x.reshape(B, -1)로 평탄화해야 합니다.",
        )
    if x.ndim != 2:
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected="2D tensor (B, D_in)",
            actual=str(x.shape),
            hint="입력 차원은 2차원이어야 합니다.",
        )
    if weight.ndim != 2:
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected="2D weight matrix (D_in, D_out)",
            actual=str(weight.shape),
            hint="가중치는 2차원 행렬이어야 합니다.",
        )

    batch_size, in_dim = x.shape
    w_in, w_out = weight.shape
    if in_dim != w_in:
        hint = "가중치 행렬이 전치(W.T)되었는지 또는 입력 피처 수가 맞는지 확인하세요."
        if in_dim == w_out:
            hint = f"가중치 Shape {weight.shape}가 전치된 형태입니다. weight.T를 사용하세요."
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected=f"(B, {w_in}) matching weight {weight.shape}",
            actual=str(x.shape),
            hint=hint,
        )

    if bias is not None and bias.shape != (w_out,):
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected=f"bias shape ({w_out},)",
            actual=str(bias.shape),
            hint="편향 벡터 길이는 출력 차원 D_out과 같아야 합니다.",
        )

    return (batch_size, in_dim), (batch_size, w_out)


def safe_linear_forward(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    layer_name: str = "Linear",
) -> np.ndarray:
    """차원 사전/사후 검증을 통과한 경우에만 행렬 곱 순전파를 실행합니다."""
    _, expected_out_shape = validate_linear_shapes(x, weight, bias=bias, layer_name=layer_name)
    # x: (B, D_in), weight: (D_in, D_out) -> out: (B, D_out)
    out = x @ weight
    if bias is not None:
        out = out + bias
    if out.shape != expected_out_shape:
        raise DimensionMismatchError(
            layer_name=layer_name,
            expected=str(expected_out_shape),
            actual=str(out.shape),
            hint="연산 결과 Shape가 예상 출력과 다릅니다.",
        )
    return out


def run_validation_suite() -> list[dict[str, Any]]:
    """정상 케이스와 대표 차원 불일치 4종에 대한 예외 처리 검증을 수행합니다."""
    rng = np.random.default_rng(DEFAULT_SEED)
    w_valid = rng.normal(0.0, 0.05, size=(784, 128)).astype(np.float32)  # w_valid: (784, 128)
    b_valid = np.zeros((128,), dtype=np.float32)  # b_valid: (128,)

    cases: list[dict[str, Any]] = []

    # 1. 정상 배치 입력
    x_ok = rng.normal(0.0, 1.0, size=(8, 784)).astype(np.float32)  # x_ok: (8, 784)
    out_ok = safe_linear_forward(x_ok, w_valid, b_valid, layer_name="fc1_valid")
    cases.append({"case": "valid_2d_batch", "status": "PASS", "out_shape": list(out_ok.shape)})

    # 2~5. 의도적 오류 케이스 검증 (4D 미평탄화, 1D 배치축 누락, 전치 가중치, 편향 불일치)
    bad_inputs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "unflattened_4d_image",
            rng.normal(size=(8, 1, 28, 28)).astype(np.float32),
            w_valid,
            b_valid,
        ),
        ("missing_batch_1d", rng.normal(size=(784,)).astype(np.float32), w_valid, b_valid),
        ("transposed_weight", x_ok, w_valid.T, b_valid),
        ("mismatched_bias", x_ok, w_valid, np.zeros((64,), dtype=np.float32)),
    ]

    for case_name, x_bad, w_bad, b_bad in bad_inputs:
        try:
            safe_linear_forward(x_bad, w_bad, b_bad, layer_name=f"fc1_{case_name}")
        except DimensionMismatchError as exc:
            cases.append(
                {
                    "case": case_name,
                    "status": "CAUGHT_EXPECTED_ERROR",
                    "error": str(exc),
                }
            )
            logger.info("Expected mismatch caught [%s]: %s", case_name, exc)
        else:
            raise AssertionError(f"Case {case_name} should have raised DimensionMismatchError")

    return cases


def parse_args() -> argparse.Namespace:
    """CLI 실행 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="Ch01 L2-02: 차원 불일치 자동 검증 스크립트")
    parser.add_argument("--epochs", type=int, default=1, help="검증 스위트 실행 횟수")
    parser.add_argument("--dry-run", action="store_true", help="스모크 실행 모드")
    return parser.parse_args()


def main() -> None:
    """검증 스위트를 실행하고 JSON 리포트를 data/outputs/에 저장합니다."""
    args = parse_args()
    set_seed(DEFAULT_SEED)
    ensure_output_dirs()

    repeats = 1 if args.dry_run else max(1, args.epochs)
    results: list[dict[str, Any]] = []
    with timer("shape_validation_suite") as timing:
        for _ in range(repeats):
            results = run_validation_suite()

    report_path = OUTPUT_DIR / "ch01_shape_validation_report.json"
    payload = {
        "total_cases": len(results),
        "elapsed_ms": timing["elapsed_ms"],
        "cases": results,
    }
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Validation suite passed (%d cases, %.2f ms) -> %s",
        len(results),
        timing["elapsed_ms"],
        report_path,
    )


if __name__ == "__main__":
    main()
