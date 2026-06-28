from pathlib import Path
import hashlib


def compute_file_hash(
    file_path: Path,
) -> str:

    sha = hashlib.sha256()

    with open(file_path, "rb") as f:

        while True:

            chunk = f.read(8192)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()