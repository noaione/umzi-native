"""Export checkpoints with the Python and Rust exporters and compare the packages.

The Rust exporter is correct when every package is byte-identical and both
exporters reject the same checkpoints. Build the CLI first:

    cargo build --release -p umzi-cli
    python scripts/export_parity.py [CHECKPOINT ...]

``--rust`` takes another binary with the CLI's ``export`` arguments, such as the
exporter example, which builds without the CUDA runtime:

    cargo build --release -p umzi-export --example export
    python scripts/export_parity.py --rust target/release/examples/export.exe
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "target" / "release" / ("umzi-cli.exe" if os.name == "nt" else "umzi-cli")
FORMATS = (".safetensors", ".pth", ".pt", ".ckpt")


def export(command: list[str], output: Path) -> tuple[bytes | None, str]:
    # Run the checkout's exporter, not an installed umzi_native.
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=env)
    message = (result.stderr or result.stdout).strip().splitlines()
    return (output.read_bytes() if result.returncode == 0 else None), (message[-1] if message else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", type=Path, help="default: every checkpoint in --models")
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="default: models/")
    parser.add_argument("--rust", type=Path, default=CLI, help="Rust exporter binary; default: the release CLI")
    args = parser.parse_args()
    checkpoints = args.checkpoints or sorted(p for p in args.models.iterdir() if p.suffix in FORMATS)
    failed = False
    (ROOT / "output").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "output") as directory:
        for checkpoint in checkpoints:
            outputs = [Path(directory) / f"{name}.ummodel" for name in ("python", "rust")]
            python, python_error = export(
                [sys.executable, "-m", "umzi_native", "export", str(checkpoint), "-o", str(outputs[0])], outputs[0]
            )
            rust, rust_error = export(
                [str(args.rust.resolve()), "export", str(checkpoint), "-o", str(outputs[1])], outputs[1]
            )
            if python is not None and rust is not None:
                status = "identical" if python == rust else "MISMATCH"
            elif python is None and rust is None:
                status = "both rejected"
            elif python is not None:
                status = f"not ported: {rust_error[:100]}"
            else:
                status = f"RUST ONLY (Python: {python_error})"
            failed |= status == "MISMATCH" or status.startswith("RUST ONLY")
            print(f"{checkpoint.name:70} {status}")
            for output in outputs:
                output.unlink(missing_ok=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
