"""Publish the Space.

    python space/deploy.py --mode live      # Gradio app on cpu-upgrade, sleeps after 15 min idle
    python space/deploy.py --mode static    # free static replay page (rebuilds it first)

Needs HF_TOKEN in the environment.

Gradio Spaces on the free cpu-basic tier need a PRO plan on the owner's
account, and Rik0411 has none, so live mode runs on paid cpu-upgrade (no GPU:
whisper-base is fast enough on CPU). Once the HF credits are gone, switch to
static: the same recorded outputs and the same look as a Static Space, which is
free and needs no hardware. To return to live, run --mode live again.

live uploads this directory (minus the static build and the tooling) plus the
reach_asr modules app.py imports. static uploads everything build_static.py
wrote to static/ (index.html, its sdk: static README.md, audio/) to the root of
the Space, deletes the Gradio files so nothing stale is left, and drops the
hardware back to cpu-basic.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

REPO = "Rik0411/reach-asr"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODULES = ["__init__.py", "audio_io.py", "telephony.py", "transcribe.py"]
TOOLING = {"deploy.py", "build_static.py", "record_replay.py"}
LIVE_HARDWARE = "cpu-upgrade"
SLEEP_SEC = 900


def live_ops() -> list[CommitOperationAdd]:
    ops = [
        CommitOperationAdd(p.relative_to(HERE).as_posix(), str(p))
        for p in sorted(HERE.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and "static" not in p.relative_to(HERE).parts
        and p.name not in TOOLING
    ]
    ops += [CommitOperationAdd(f"reach_asr/{m}", str(ROOT / "reach_asr" / m)) for m in MODULES]
    return ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "static"], required=True)
    ap.add_argument("--repo", default=REPO, help="target Space (default: %(default)s)")
    args = ap.parse_args()
    repo = args.repo

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not api.repo_exists(repo, repo_type="space"):
        if args.mode == "live":
            api.create_repo(repo, repo_type="space", space_sdk="gradio", private=False,
                            space_hardware=LIVE_HARDWARE, space_sleep_time=SLEEP_SEC)
        else:
            api.create_repo(repo, repo_type="space", space_sdk="static", private=False)

    existing = set(api.list_repo_files(repo, repo_type="space"))
    if args.mode == "live":
        ops = live_ops()
        keep = {op.path_in_repo for op in ops} | {".gitattributes"}
        ops += [CommitOperationDelete(f) for f in sorted(existing - keep)
                if f == "index.html" or f.startswith("audio/")]
        api.create_commit(repo, repo_type="space", operations=ops,
                          commit_message="Deploy live demo from CyberRik/reach-asr space/")
        api.request_space_hardware(repo, LIVE_HARDWARE, sleep_time=SLEEP_SEC)
        api.set_space_sleep_time(repo, SLEEP_SEC)
    else:
        # Always rebuild: static/audio/ is gitignored (copies of examples/ and replay/),
        # so a fresh clone has the page but not its audio until the build runs.
        import sys

        sys.path.insert(0, str(HERE))
        import build_static

        build_static.main()
        static = HERE / "static"
        files = [p for p in sorted(static.rglob("*")) if p.is_file()]
        ops = [CommitOperationAdd(p.relative_to(static).as_posix(), str(p)) for p in files]
        keep = {op.path_in_repo for op in ops} | {".gitattributes"}
        ops += [CommitOperationDelete(f) for f in sorted(existing) if f not in keep]
        api.create_commit(repo, repo_type="space", operations=ops,
                          commit_message="Switch to the static replay page (no hardware)")
        try:
            api.request_space_hardware(repo, "cpu-basic")
        except Exception as exc:  # a static Space needs no hardware; report and carry on
            print(f"[note] hardware request: {type(exc).__name__}: {str(exc)[:200]}")

    rt = api.get_space_runtime(repo)
    print(f"{repo}: stage={rt.stage} hardware={rt.hardware} requested={rt.requested_hardware} "
          f"sleep_time={rt.sleep_time}")


if __name__ == "__main__":
    main()
