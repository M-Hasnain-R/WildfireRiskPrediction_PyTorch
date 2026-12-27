"""Print PyTorch hardware availability and test a tiny tensor operation."""

from __future__ import annotations

import torch

from src.training.runtime import get_device


def main() -> int:
    print("=" * 72)
    print("PYTORCH DEVICE CHECK")
    print("=" * 72)
    device = get_device()

    try:
        sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
        result = sample @ sample
        print(f"Test tensor device: {sample.device}")
        print(f"Test result:\n{result}")
        print("Device test: SUCCESS")
    except Exception as exc:  # report diagnostics instead of hiding the reason
        print(f"Device test: FAILED ({type(exc).__name__}: {exc})")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
