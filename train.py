"""Trains EchoAI again on everything the archive has. A scheduled task runs it every day.

    python train.py

The model, its report and the history of every training go to E:\\Deep Dungeon Data\\training\\echo. The plugins only get a new model when
somebody copies it here, over echo-ai.json, with the plugins' tests passing.
"""
import ctypes, datetime, os, subprocess
import shared
from archive_common import ROOT, log

PYTHON = os.path.join(ROOT, "training", "venv", "Scripts", "python.exe")
HERE, OUT = os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "training", "echo")


def keep_out_of_the_way():
    """Idle priority, on the efficiency cores of an i7-14700K: the game may be running. What this starts inherits both."""
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    me = ctypes.c_void_p(kernel.GetCurrentProcess())
    kernel.SetPriorityClass(me, 0x40)
    kernel.SetProcessAffinityMask(me, ctypes.c_size_t(0xFFF0000))
    os.environ["OMP_NUM_THREADS"] = "10"


def main():
    if not os.path.exists(PYTHON):
        return
    keep_out_of_the_way()
    os.makedirs(OUT, exist_ok=True)
    examples, said = os.path.join(ROOT, "training", "examples.npz"), []
    for args in (["risk_data.py", examples], ["echo_export.py", examples, os.path.join(OUT, "echo-ai.json")]):
        run = subprocess.run([PYTHON, *args], cwd=HERE, capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        said.append(run.stdout + (run.stderr[-2000:] if run.returncode else ""))
        if run.returncode:
            log(f"echo-ai: {args[0]} failed, see training\\echo\\REPORT.txt")
            break
    else:
        log("echo-ai: trained again" + (", something is READY" if "READY" in said[-1] else ""))
    with open(os.path.join(OUT, "REPORT.txt"), "w", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}\n" + "\n".join(said))


if __name__ == "__main__":
    main()
