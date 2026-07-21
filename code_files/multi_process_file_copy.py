import os
import shutil
import multiprocessing
from pathlib import Path


def copy_single_file(task):
    """Copy a single file from source to destination."""
    src, dst = task
    try:
        shutil.copy2(src, dst)
        return (src, dst, "success")
    except Exception as e:
        return (src, dst, f"error: {e}")


def copy_files_parallel(src_dir, dst_dir, max_workers=None):
    """Copy all files from src_dir to dst_dir using multiprocessing."""
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)

    if not src_path.exists():
        raise FileNotFoundError(f"Source directory '{src_dir}' does not exist.")

    # Gather all file paths (flat list or nested, handle subdirs)
    files = [f for f in src_path.rglob('*') if f.is_file()]
    if not files:
        print("No files found to copy.")
        return []

    # Prepare tasks and ensure destination subdirs exist
    os.makedirs(dst_path, exist_ok=True)
    tasks = []
    for f in files:
        relative = f.relative_to(src_path)
        dest_file = dst_path / relative
        os.makedirs(dest_file.parent, exist_ok=True)
        tasks.append((str(f), str(dest_file)))

    if max_workers is None:
        max_workers = min(len(files), multiprocessing.cpu_count())

    results = []
    with multiprocessing.Pool(processes=max_workers) as pool:
        results = pool.map(copy_single_file, tasks)

    # Summary
    success = [r for r in results if r[2] == "success"]
    errors = [r for r in results if r[2] != "success"]
    print(f"Copied {len(success)} file(s) successfully.")
    if errors:
        print(f"Failed to copy {len(errors)} file(s):")
        for src, dst, err in errors:
            print(f"  {src} -> {dst}: {err}")

    return results


if __name__ == "__main__":
    # --- Demo setup: create temp source files and copy them ---
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "source"
        dst = Path(tmpdir) / "dest"
        os.makedirs(src)

        # Create sample files
        for i in range(20):
            fpath = src / f"file_{i:03d}.txt"
            fpath.write_text(f"Content of file {i}\n")

        # Run parallel copy
        print(f"Source directory: {src}")
        print(f"Destination directory: {dst}\n")
        copy_files_parallel(src, dst)

        # Verify all files match
        src_files = set(str(p) for p in src.rglob('*') if p.is_file())
        dst_files = set(str(p).replace('\\', '/') for p in dst.rglob('*') if p.is_file())
        normalized_src = {s.replace(str(src), "source") for s in src_files}
        print(f"\nVerification: all files matched = {normalized_src == dst_files}")
