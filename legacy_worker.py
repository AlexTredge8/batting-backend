"""Runs one analysis in its own process, so its memory is given back when it ends and a clip that hangs is stopped.

    python legacy_worker.py <job.json>      started by api.py, never by hand

The analysis itself is unchanged. The process that opens the video gets no credentials.
"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "SUPABASE", "DATABASE")


class TimedOut(Exception):
    pass


def analyse(folder: Path, timeout_s: float, video_path: str, **arguments) -> dict:
    job, result, log = (folder / name for name in ("_job.json", "_result.json", "_worker.log"))
    job.write_text(json.dumps({"video_path": video_path, "result": str(result), **arguments}))
    env = {k: v for k, v in os.environ.items() if not any(m in k.upper() for m in SECRET_MARKERS)}
    with open(log, "wb") as out:
        process = subprocess.Popen([sys.executable, __file__, str(job)], cwd=Path(__file__).parent, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        process.wait(timeout_s)
    except subprocess.TimeoutExpired:
        raise TimedOut from None
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)      # and any ffmpeg it left behind
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
    try:
        if process.returncode != 0:
            raise RuntimeError(f"analysis process exit {process.returncode}\n{log.read_text(errors='replace')[-3000:]}")
        return json.loads(result.read_text())
    finally:
        for file in (job, result, log):
            file.unlink(missing_ok=True)


def main() -> None:
    arguments = json.loads(Path(sys.argv[1]).read_text())
    result = Path(arguments.pop("result"))
    from fastapi.encoders import jsonable_encoder
    from run_analysis import run_full_analysis
    result.write_text(json.dumps(jsonable_encoder(run_full_analysis(**arguments))))


if __name__ == "__main__":
    main()
