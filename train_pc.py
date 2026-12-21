"""Run the standalone notebook or large training job on Windows via SSH."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

import torch

from generator import SectionVAE, WEIGHTS

NOTEBOOK = Path(__file__).with_name("ScanBIM-remote.ipynb")

# This part runs under the Windows Python launcher. Keep pip and the training
# subprocess separate from the user's default Python environment.
BOOTSTRAP = r'''
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import venv

root = Path(os.environ["LOCALAPPDATA"]) / "ScanBIM"
env = root / f"gpu{sys.version_info.major}{sys.version_info.minor}"
python = env / "Scripts" / "python.exe"
if not python.is_file():
    print("Creating ScanBIM environment:", env)
    venv.create(env, with_pip=True)

def install(*args):
    subprocess.run([python, "-m", "pip", "install", "--no-input", "--progress-bar", "off", *args], check=True)

probe = subprocess.run([python, "-c", "import numpy, torch; assert torch.version.cuda == '12.8'"],
                       stderr=subprocess.DEVNULL)
if probe.returncode:
    install("numpy>=2,<3")
    install("torch==2.10.0+cu128", "--index-url", "https://download.pytorch.org/whl/cu128")

with tempfile.TemporaryDirectory(dir=root) as folder:
    import base64
    for name, encoded in files.items():
        (Path(folder) / name).write_bytes(base64.b64decode(encoded, validate=True))
    script = Path(folder) / "train.py"
    script.write_text(source, encoding="utf-8")
    subprocess.run([python, "-X", "utf8", "-u", script], cwd=folder, check=True)
'''

RETURN_WEIGHTS = '''
import hashlib
payload = output.read_bytes()
print("SCANBIM_RESULT", hashlib.sha256(payload).hexdigest(), base64.b64encode(payload).decode("ascii"))
'''


def training_source():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    if WEIGHTS.is_file():
        checkpoint = base64.b64encode(WEIGHTS.read_bytes()).decode("ascii")
        cells.insert(0, f"mac_checkpoint = {checkpoint!r}")
    return "\n\n".join(cells) + RETURN_WEIGHTS


def job_source(large):
    files = {}
    if large:
        for name in ("generator.py", "training.py", "large_training.py", "section.pt", "sections-dense.npz"):
            files[name] = base64.b64encode(NOTEBOOK.with_name(name).read_bytes()).decode("ascii")
        source = """
import base64
from pathlib import Path
import torch
import large_training
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
output = Path("selected.pt")
large_training.run("sections-dense.npz", output)
""" + RETURN_WEIGHTS
    else:
        source = training_source()
    return f"files = {ascii(files)}\nsource = {ascii(source)}\n" + BOOTSTRAP


def run_remote(host, expected_name=None, launcher="py -3", identity=None, large=False):
    # Confirm the PC name before sending any training data over the authenticated session.
    script = job_source(large)
    remote = (f'{launcher} -X utf8 -u -c "import platform,sys; '
              'print(platform.node(),flush=True); exec(sys.stdin.read())"')
    command = ["ssh", "-T", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=30"]
    if identity:
        command.extend(["-i", str(identity), "-o", "IdentitiesOnly=yes",
                        "-o", "PreferredAuthentications=publickey"])
    command.extend(["--", host, remote])
    result = None
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        name = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not name:
            raise RuntimeError("Нет ответа от Python на ПК. Проверьте SSH и команду запуска Python.")
        allowed = [expected_name] if isinstance(expected_name, str) else expected_name
        if allowed and name.casefold() not in {item.casefold() for item in allowed}:
            raise RuntimeError(f"Ожидался {' или '.join(allowed)}, получен ответ {name!r}. Данные не отправлены.")
        print(f"Подключено к {name}. Отправляю учебные сечения.", flush=True)
        proc.stdin.write(script.encode("ascii"))
        proc.stdin.close()
        for raw in proc.stdout:
            if raw.startswith(b"SCANBIM_RESULT "):
                result = raw.split()
            elif not raw.startswith("Скачайте файл".encode()):
                print(raw.decode("utf-8", errors="replace").rstrip(), flush=True)
        if proc.wait():
            raise RuntimeError("Проверьте вывод SSH, Python на ПК и доступность CUDA.")
    if not result or len(result) != 3:
        raise RuntimeError("ПК не вернул веса.")
    payload = base64.b64decode(result[2], validate=True)
    if hashlib.sha256(payload).hexdigest().encode() != result[1]:
        raise RuntimeError("Контрольная сумма весов не совпала.")
    return payload


def activate(payload, destination):
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    model = SectionVAE()
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("В полученных весах обнаружены NaN или бесконечности.")
    # Keep a versioned copy of the previous model before the atomic switch.
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        torch.save(model.state_dict(), temporary)
        if destination.exists():
            backup = destination.with_name(f"section-before-{uuid4().hex[:10]}.pt")
            os.link(destination, backup)
            print("Предыдущие веса:", backup)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение ScanBIM на Windows по SSH")
    parser.add_argument("host", help="пользователь@имя-ПК или пользователь@IP")
    parser.add_argument("--expected-name", action="append", help="Ожидаемое имя ПК Windows")
    parser.add_argument("--identity", type=Path, help="Закрытый SSH-ключ на Mac")
    parser.add_argument("--launcher", choices=["py -3", "py -3.14", "py -3.12", "python"], default="py -3")
    parser.add_argument("--large", action="store_true", help="24 000 шагов на sections-dense.npz")
    args = parser.parse_args()
    try:
        destination = WEIGHTS.with_name("section-candidate.pt") if args.large else WEIGHTS
        activate(run_remote(args.host, args.expected_name, args.launcher, args.identity, args.large), destination)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Ошибка запуска: {exc}")
    print("Сохранено:", destination)
