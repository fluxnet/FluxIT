"""Clean output folders in an e2e test directory.

Removes all files from out_fluxit/, out_eddypro/, and out_ep_minimal/
so both tools start from scratch with no cached results.

Usage:
    python tests/e2e/e2e_clean.py <test_folder>
"""

import argparse
import shutil
import time
from pathlib import Path

OUTPUT_DIRS = ["out_fluxit", "out_eddypro", "out_ep_minimal", "out_fluxit_1file", "out_eddypro_1file"]

MAX_RETRIES = 5
RETRY_DELAY = 2  # seconds


def clean(test_folder: Path) -> None:
    # Also clean auto-created .fluxit store directories
    all_dirs = list(OUTPUT_DIRS)
    for p in test_folder.glob("*.fluxit"):
        if p.is_dir():
            all_dirs.append(p.name)
    for name in all_dirs:
        d = test_folder / name
        if not d.exists():
            continue
        count = sum(1 for _ in d.rglob("*") if _.is_file())
        for attempt in range(MAX_RETRIES):
            try:
                shutil.rmtree(d)
                break
            except PermissionError as e:
                if attempt < MAX_RETRIES - 1:
                    print(f"  {name}/: locked ({e}), retrying in {RETRY_DELAY}s "
                          f"({attempt + 1}/{MAX_RETRIES})...")
                    time.sleep(RETRY_DELAY)
                else:
                    raise SystemExit(
                        f"Cannot clean {name}/ after {MAX_RETRIES} attempts. "
                        f"Close any process using it and try again."
                    )
        d.mkdir()
        print(f"  cleaned {name}/ ({count} files removed)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean e2e output folders")
    parser.add_argument("test_folder", type=Path, help="Path to e2e test directory")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    print(f"Cleaning outputs in {folder}")
    clean(folder)
    print("Done.")


if __name__ == "__main__":
    main()
