"""Prepare a local environment and open the dashboard after it is ready."""

import os
import shutil
import socket
import subprocess
import sys
import time
import venv
import webbrowser
from importlib import metadata
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def environment():
    if sys.version_info[:2] != (3, 10):
        # Keep the fitted models on their original dependency versions.
        runtime = Path(".runtime").resolve()
        binary = "uv.exe" if os.name == "nt" else "uv"
        uv = shutil.which("uv") or runtime / binary
        if not Path(uv).is_file():
            tools = runtime / "tools"
            uv = next(tools.rglob(binary), tools / binary)
            if not uv.is_file():
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--target",
                     str(tools), "uv==0.13.15"], check=True
                )
                if not uv.is_file():
                    uv = next(tools.rglob(binary))
        print("Preparing the isolated dashboard environment...", flush=True)
        raise SystemExit(subprocess.call([
            str(uv), "run", "--no-project", "--python", "3.10",
            "--with-requirements", "requirements.txt", "python", "launcher.py",
        ]))
    packages = Path("requirements.txt").read_text().splitlines()
    try:
        if all(
            metadata.version(name) == version
            for name, version in (line.split("==") for line in packages if line.strip())
        ):
            return sys.executable
    except metadata.PackageNotFoundError:
        pass
    folder = Path(".runtime/venv310")
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.create(folder, with_pip=True)
    subprocess.run([python, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
    return str(python)


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def serve():
    os.chdir(Path(__file__).resolve().parent)
    python = environment()
    port = available_port()
    url = f"http://127.0.0.1:{port}/"
    command = [
        python,
        "-m",
        "streamlit",
        "run",
        "dashboard.py",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]
    server = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + 90
        while server.poll() is None:
            if time.monotonic() > deadline:
                raise SystemExit(
                    "Server did not respond within 90 seconds. Please restart Outreach."
                )
            try:
                with urlopen(url + "_stcore/health", timeout=1) as response:
                    if response.read().strip() == b"ok":
                        break
            except (URLError, OSError):
                pass
            time.sleep(0.25)
        if server.poll() is not None:
            raise SystemExit("Dashboard could not start. See the error above.")
        print(f"Dashboard ready at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
        if os.environ.get("OUTREACH_NO_BROWSER") != "1":
            if sys.platform == "darwin":
                subprocess.run(["open", url], check=False)
            else:
                webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(serve())
