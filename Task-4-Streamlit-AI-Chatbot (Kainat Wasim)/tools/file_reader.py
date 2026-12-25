"""Sandboxed reader for .txt files inside the data folder."""

from pathlib import Path

from langchain_core.tools import tool

from config import DATA_DIR

MAX_BYTES = 100_000


def read_data_file(filename: str, data_dir: Path = DATA_DIR) -> str:
    """Return the text of a .txt file located inside data_dir.

    Raises:
        ValueError: For unsafe paths, unsupported or oversized files.
        FileNotFoundError: If the file does not exist.
    """
    name = filename.strip().replace("\\", "/")
    if name.startswith("data/"):
        name = name[len("data/"):]
    if not name or "\x00" in name or ":" in name:
        raise ValueError("Invalid file name.")

    root = data_dir.resolve()
    path = (root / name).resolve()  # collapses ".." and follows symlinks
    if not path.is_relative_to(root):
        raise ValueError("Access denied: only files in data/ can be read.")
    if path.suffix.lower() != ".txt":
        raise ValueError("Unsupported format: only .txt files are allowed.")
    if not path.is_file():
        available = ", ".join(sorted(p.name for p in root.glob("*.txt")))
        raise FileNotFoundError(
            f"File not found. Available files: {available or 'none'}"
        )
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"File is larger than {MAX_BYTES} bytes.")
    return path.read_text(encoding="utf-8-sig")


@tool
def file_reader(filename: str) -> str:
    """Read a .txt file from the local data folder, e.g. "sample.txt"."""
    try:
        return read_data_file(filename) or "The file is empty."
    except UnicodeDecodeError:
        return "Error: the file is not valid UTF-8 text."
    except (ValueError, FileNotFoundError) as exc:
        return f"Error: {exc}"
    except OSError:
        return "Error: the file could not be read."
