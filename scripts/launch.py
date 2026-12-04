"""Common setup and launch entry point for Make and Windows."""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STAMP = ENV / ".fruits-requirements"
URLS = {
    "yolov8m-oiv7.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m-oiv7.pt",
    "v5_6_ru.pt": "https://models.silero.ai/models/tts/ru/v5_6_ru.pt",
}


def run(*args, **kwargs):
    subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def install(mode):
    requirements = [ROOT / "requirements-app.txt"]
    if mode == "pretrained":
        requirements.append(ROOT / "requirements-pretrained.txt")
    elif (ROOT / "requirements-ml.txt").is_file():
        requirements.append(ROOT / "requirements-ml.txt")

    if not PYTHON.is_file():
        if (ENV / "pyvenv.cfg").exists():
            raise RuntimeError("The .venv is for another platform or Python installation. Rename it and retry.")
        print("Creating .venv…", flush=True)
        venv.create(ENV, with_pip=True)
    env_version = subprocess.check_output(
        [PYTHON, "-c", "import sys; print(sys.version_info[:2] == (3, 12))"],
        text=True,
    ).strip()
    if env_version != "True":
        raise RuntimeError("The existing .venv needs Python 3.12. Rename it and retry.")

    fingerprint = hashlib.sha256(mode.encode())
    for req in requirements:
        fingerprint.update(req.read_bytes())
    version = fingerprint.hexdigest()
    if STAMP.is_file() and STAMP.read_text() == version:
        return

    if subprocess.run([PYTHON, "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode:
        run(PYTHON, "-m", "ensurepip")
    cpu_index = (sys.platform.startswith("linux") or os.name == "nt") and platform.machine().lower() in {
        "x86_64", "amd64",
    }
    # PyTorch is also needed for Silero. Prefer the smaller CPU wheels on x64.
    torch_args = ["torch"]
    if mode == "pretrained":
        torch_args.append("torchvision")
    if cpu_index:
        torch_args.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
    run(PYTHON, "-m", "pip", "install", *torch_args)
    pip_args = [arg for path in requirements for arg in ("-r", str(path))]
    run(PYTHON, "-m", "pip", "install", *pip_args)
    STAMP.write_text(version)


def download(path, expected):
    def checksum(file_path):
        with file_path.open("rb") as src:
            return hashlib.file_digest(src, "sha256").hexdigest()

    if path.is_file() and checksum(path) == expected:
        return

    import certifi
    import ssl

    print(f"Downloading {path.name}…", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        with urlopen(URLS[path.name], context=context, timeout=60) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum(temporary) != expected:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}. Download discarded.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_weights(mode):
    sys.path.insert(0, str(ROOT))
    from app import voice

    download(voice.WEIGHTS, voice.SHA256)
    if mode == "pretrained":
        from app import pretrained

        download(pretrained.WEIGHTS, pretrained.SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "setup", "test", "weights"), default="run", nargs="?")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Install Python 3.12 and make sure it is available in your terminal.")
    detector = ROOT / "ml/detector.py"
    mode = os.getenv("FRUITS_MODE", "model" if detector.is_file() else "pretrained")
    if mode not in {"pretrained", "model"}:
        raise RuntimeError("FRUITS_MODE must be pretrained or model.")
    if mode == "model" and not detector.is_file():
        raise RuntimeError("Team model mode requires ml/detector.py and the team weights.")
    if args.action == "weights":
        fetch_weights(mode)
        return
    install(mode)
    if args.action == "test":
        run(PYTHON, "-m", "unittest", "discover", "-s", "tests/app", "-v")
        return
    run(PYTHON, __file__, "weights")
    if args.action == "run":
        env = dict(os.environ, FRUITS_MODE=mode, YOLO_OFFLINE="true")
        run(PYTHON, "-m", "streamlit", "run", "app/main.py", env=env)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Launch failed: {error}", file=sys.stderr)
        raise SystemExit(1)
