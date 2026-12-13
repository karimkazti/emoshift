"""One-command installer for the optional Seed-VC v2 neural backend."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKENDS = ROOT / "backends"
SEEDVC_DIR = BACKENDS / "seed-vc"
REPO_URL = "https://github.com/Plachtaa/seed-vc.git"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f">>> {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=str(cwd) if cwd else None)


def main() -> None:
    BACKENDS.mkdir(parents=True, exist_ok=True)
    if not SEEDVC_DIR.exists():
        run(["git", "clone", "--depth", "1", REPO_URL, str(SEEDVC_DIR)])
    else:
        print(f"Seed-VC already cloned at {SEEDVC_DIR}")

    req = SEEDVC_DIR / "requirements.txt"
    if req.exists():
        run([sys.executable, "-m", "pip", "install", "-r", str(req)])
    print("\nDone! Seed-VC neural backend is ready for EmoShift.")


if __name__ == "__main__":
    main()
