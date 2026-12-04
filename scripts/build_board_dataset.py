"""Build a board-disjoint train/val dataset from a native split manifest.

The manifest produced by ``tmp/build_new_dataset.py`` records each sample's
raw directory (``.../<board>/<frame>/原始数据``).  A random frame split leaks
the same board texture into both splits; this script re-splits strictly by
board while keeping the native sample directories intact.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="datasets/waam_batch2")
    p.add_argument(
        "--manifest", default="datasets/waam_batch2/split_manifest.json"
    )
    p.add_argument("--out", default="datasets/waam_r8")
    p.add_argument("--val-board", nargs="+", default=["第五块板标注"])
    p.add_argument(
        "--mode", choices=("symlink", "hardlink", "copy"), default="hardlink"
    )
    return p


def _board_of(raw_dir: str) -> str:
    parts = Path(raw_dir.replace("\\", "/")).parts
    if len(parts) < 3:
        raise ValueError(f"cannot infer board from raw_dir={raw_dir!r}")
    return parts[2]


def _place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src.resolve(), dst, target_is_directory=True)
    elif mode == "hardlink":
        shutil.copytree(src, dst, copy_function=os.link)
    else:
        shutil.copytree(src, dst)


def main() -> None:
    args = build_parser().parse_args()
    src = Path(args.src)
    out = Path(args.out)
    val_boards = set(args.val_board)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    rows = []
    counts = Counter()
    for rec in manifest:
        board = _board_of(rec["raw_dir"])
        split = "val" if board in val_boards else "train"
        source = src / rec["split"] / rec["id"]
        if not source.is_dir():
            raise FileNotFoundError(source)
        _place(source, out / split / rec["id"], args.mode)
        row = dict(rec)
        row["board"] = board
        row["split"] = split
        row["out_dir"] = str(out / split / rec["id"])
        rows.append(row)
        counts[(split, board)] += 1

    out.mkdir(parents=True, exist_ok=True)
    (out / "split_manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[board-split] mode=", args.mode, "val boards=", sorted(val_boards))
    for (split, board), n in sorted(counts.items()):
        print(f"  {split:5s} {board}: {n}")
    print(f"[board-split] wrote {out}")


if __name__ == "__main__":
    main()