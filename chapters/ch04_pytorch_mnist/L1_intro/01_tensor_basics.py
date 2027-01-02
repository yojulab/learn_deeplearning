# %% [markdown]
# # Ch04 L1-01: PyTorch Tensor 기초 — 생성, View/Reshape, Broadcasting, Device 이동
#
# 딥러닝 모델 구현의 기본 단위인 `torch.Tensor`의 생성, 메모리 연속성(`contiguous`)과
# `view`/`reshape` 차이, 브로드캐스팅 규칙, CPU/CUDA/MPS 디바이스 간 이동을 실습합니다.

# %%
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

# 헤드리스(GUI 없는) 환경에서도 그래프를 PNG로 저장하기 위해 Agg 백엔드 사용
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import torch


def _resolve_output_dir() -> Path:
    """실행 환경에 맞는 산출물 저장 경로를 반환합니다."""
    if "__file__" in globals():
        out_dir = Path(__file__).resolve().parents[3] / "data" / "outputs"
    else:
        out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def select_device() -> torch.device:
    """사용 가능한 최적 연산 디바이스(CUDA -> MPS -> CPU)를 반환합니다."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def demo_tensor_creation_and_shapes() -> None:
    """텐서 생성 및 View/Reshape/Contiguous 동작 차이를 확인합니다."""
    torch.manual_seed(42)
    # 28x28 흑백 이미지 배치 시뮬레이션: x: (B=4, C=1, H=28, W=28)
    x = torch.randn(4, 1, 28, 28, dtype=torch.float32)
    flat_view = x.view(4, -1)  # (4, 784)
    assert flat_view.shape == (4, 784)

    # 전치(transpose) 후에는 메모리 연속성이 깨져 view() 호출 시 RuntimeError 발생
    mat = torch.arange(12, dtype=torch.float32).view(3, 4)  # (3, 4)
    mat_t = mat.t()  # (4, 3), is_contiguous() == False
    assert not mat_t.is_contiguous()

    try:
        _ = mat_t.view(2, 6)
        raise AssertionError("비연속 텐서에서 view()가 실패해야 합니다.")
    except RuntimeError as err:
        print(f"[예상된 view 예외] {err}")

    # reshape() 또는 .contiguous().view()로 안전하게 변형
    safe_reshaped = mat_t.reshape(2, 6)  # (2, 6)
    safe_contig = mat_t.contiguous().view(2, 6)  # (2, 6)
    assert torch.equal(safe_reshaped, safe_contig)
    print(f"[Shape 확인] x={tuple(x.shape)} -> flat={tuple(flat_view.shape)}")


# %%
def demo_broadcasting() -> None:
    """이미지 배치 정규화 및 편향 덧셈에서의 브로드캐스팅 규칙을 검증합니다."""
    # batch_imgs: (B=8, C=3, H=16, W=16)
    batch_imgs = torch.rand(8, 3, 16, 16, dtype=torch.float32)
    # 채널별 평균/표준편차: mean: (1, 3, 1, 1), std: (1, 3, 1, 1)
    channel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    channel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    normalized = (batch_imgs - channel_mean) / channel_std  # (8, 3, 16, 16)
    assert normalized.shape == batch_imgs.shape

    # 선형 계층 편향 브로드캐스팅: hidden: (8, 128), bias: (128,)
    hidden = torch.randn(8, 128)
    bias = torch.ones(128)
    out = hidden + bias  # (8, 128)
    assert out.shape == (8, 128)
    print(f"[Broadcasting 확인] normalized={tuple(normalized.shape)}, out={tuple(out.shape)}")


def demo_device_transfer_and_benchmark(epochs: int, out_path: Path) -> None:
    """텐서를 타겟 디바이스로 이동시키고 반복 행렬곱 시간을 측정·시각화합니다."""
    device = select_device()
    cpu_times_ms: list[float] = []
    dev_times_ms: list[float] = []

    a_cpu = torch.randn(256, 256)  # (256, 256)
    b_cpu = torch.randn(256, 256)  # (256, 256)
    a_dev = a_cpu.to(device)  # (256, 256)
    b_dev = b_cpu.to(device)  # (256, 256)

    for _ in range(epochs):
        t0 = time.perf_counter()
        _ = a_cpu @ b_cpu  # (256, 256)
        cpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        c_dev = a_dev @ b_dev  # (256, 256)
    # 비동기 가속기(CUDA/MPS)는 커널 완료 전에 파이썬으로 반환되므로 synchronize() 후 시간 측정
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        dev_times_ms.append((time.perf_counter() - t1) * 1000.0)
        assert c_dev.device.type == device.type

    print(
        f"[Device={device}] avg CPU={sum(cpu_times_ms) / len(cpu_times_ms):.3f}ms, "
        f"avg {device.type}={sum(dev_times_ms) / len(dev_times_ms):.3f}ms"
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    iters = list(range(1, len(cpu_times_ms) + 1))
    ax.plot(iters, cpu_times_ms, marker="o", label="CPU matmul (ms)")
    ax.plot(iters, dev_times_ms, marker="s", label=f"{device.type.upper()} matmul (ms)")
    ax.set_title("256x256 Matrix Multiply Timing by Device")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Elapsed (ms)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# %%
def parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(description="PyTorch Tensor 기초 및 디바이스 이동 실습")
    parser.add_argument("--epochs", type=int, default=5, help="디바이스 벤치마크 반복 횟수")
    parser.add_argument("--dry-run", action="store_true", help="빠른 스모크 검증 실행")
    args, _ = parser.parse_known_args()
    return args


def main() -> None:
    """텐서 기초 실습 전체 단계를 실행합니다."""
    args = parse_args()
    demo_tensor_creation_and_shapes()
    demo_broadcasting()
    iters = 2 if args.dry_run else max(1, args.epochs)
    out_path = _resolve_output_dir() / "ch04_l1_tensor_device_bench.png"
    demo_device_transfer_and_benchmark(epochs=iters, out_path=out_path)
    print(f"[저장 완료] {out_path}")


if __name__ == "__main__":
    main()
