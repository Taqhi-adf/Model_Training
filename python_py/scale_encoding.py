import gc
from pathlib import Path
import sys
from typing import List
import numpy as np

# Ensure repository root is on sys.path so `minbpe` can be imported when running as a .py script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import RegexTokenizer

TOKENIZER_REL_PATH = Path("../output/tokenizer/darija_tokenizer.model")
CORPUS_REL_PATH = Path("../data/AtlaSetCombined.txt")
OUTPUT_REL_PATH = Path("../output/encoded_data/encoded_atlaset.npy")
BATCH_SIZE = 100_000_000


def load_tokenizer(model_file: Path) -> RegexTokenizer:
    """Load trained RegexTokenizer from disk."""
    if not model_file.exists() or not model_file.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {model_file}")
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def encode_file_in_batches(
    file_path: Path,
    tokenizer: RegexTokenizer,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Read a text file in character chunks and encode into a 1D int64 NumPy array."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    encoded_tokens: List[int] = []
    chunk_idx = 0

    with file_path.open("r", encoding="utf-8") as f:
        while True:
            chunk = f.read(batch_size)
            if not chunk:
                break
            chunk_idx += 1
            batch_tokens = tokenizer.encode(chunk)
            encoded_tokens.extend(batch_tokens)
            print(
                f"Chunk {chunk_idx} ({len(chunk):,} chars) -> "
                f"{len(encoded_tokens):,} total tokens so far."
            )

    token_array = np.array(encoded_tokens, dtype=np.int64)
    encoded_tokens.clear()
    gc.collect()
    return token_array


def save_encoded_array(array: np.ndarray, output_path: Path) -> None:
    """Save encoded token array to disk as a .npy file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, array)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    tokenizer_path = (script_dir / TOKENIZER_REL_PATH).resolve()
    corpus_path = (script_dir / CORPUS_REL_PATH).resolve()
    output_path = (script_dir / OUTPUT_REL_PATH).resolve()

    tokenizer = load_tokenizer(tokenizer_path)
    token_array = encode_file_in_batches(
        file_path=corpus_path,
        tokenizer=tokenizer,
        batch_size=BATCH_SIZE,
    )
    print(f"Total tokens: {len(token_array):,}")

    save_encoded_array(token_array, output_path)
    print(f"Saved encoded tokens to: {output_path}")

    del token_array
    gc.collect()


if __name__ == "__main__":
    main()
