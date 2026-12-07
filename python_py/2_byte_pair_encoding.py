from pathlib import Path
import re
import sys
import pandas as pd

# Ensure parent directory is on sys.path so `minbpe` can be imported when running as a .py script.
# Install dependencies in your terminal before running: pip install tqdm pandas && pip install -e ..
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import BasicTokenizer

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

ENCRYPTION_MESSAGE = (
    "Messages and calls are end-to-end encrypted. "
    "No one outside of this chat, not even WhatsApp, can read or listen to them. Tap to learn more."
)
MEDIA_PATTERNS = ("<Media omitted>", "<attached:")
EDITED_MESSAGE = "<This message was edited>"
DELETED_MESSAGE = "You deleted this message"
CREATED_GROUP_MESSAGE = "created group"
ADDED_TO_GROUP_MESSAGE = "added you"

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_PATTERN = re.compile(r"https?://(?:[a-zA-Z0-9$-_@.&+!*,]|(?:%[0-9a-fA-F]{2}))+")
TAGGING_PATTERN = re.compile(r"@[\w]+")
IOS_BRACKET_PATTERN = re.compile(
    r"\[(\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\]"
)
MESSAGE_PATTERN = re.compile(
    r"(\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)"
    r"\s*(?:-|\~)?\s*([^:\n]+?):\s*(.*?)(?=\n\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}|\Z)",
    re.DOTALL,
)


def _is_unwanted_line(line: str) -> bool:
    return (
        not line
        or line == "null"
        or ENCRYPTION_MESSAGE in line
        or DELETED_MESSAGE in line
        or CREATED_GROUP_MESSAGE in line
        or ADDED_TO_GROUP_MESSAGE in line
        or any(pattern in line for pattern in MEDIA_PATTERNS)
        or bool(EMAIL_PATTERN.search(line))
        or bool(URL_PATTERN.search(line))
    )


def _normalize_text(text: str) -> str:
    text = text.replace("\u202f", " ").replace("\u00a0", " ")
    text = text.replace("\u200e", "").replace("\u200f", "")
    text = IOS_BRACKET_PATTERN.sub(r"\1", text)
    return text


def read_whatsapp_chat(file_path: Path | str) -> pd.DataFrame:
    """Parse a WhatsApp exported .txt chat file into a clean DataFrame."""
    path = Path(file_path)
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    normalized_text = _normalize_text(raw_text)

    filtered_lines: list[str] = []
    for raw_line in normalized_text.splitlines():
        cleaned = raw_line.strip()
        if _is_unwanted_line(cleaned):
            continue
        cleaned = cleaned.replace(EDITED_MESSAGE, "").strip()
        cleaned = TAGGING_PATTERN.sub("", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if cleaned:
            filtered_lines.append(cleaned)

    content = "\n".join(filtered_lines)
    matches = MESSAGE_PATTERN.findall(content)

    if not matches:
        return pd.DataFrame(columns=["timestamp", "sender", "message"])

    df = pd.DataFrame(matches, columns=["timestamp", "sender", "message"])
    df["sender"] = df["sender"].str.strip()
    df["message"] = df["message"].str.strip()
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], format="mixed", dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["timestamp"]).reset_index(drop=True)
    return df


def load_all_chats(data_directory: Path | str) -> dict[str, pd.DataFrame]:
    """Load all .txt WhatsApp chat files from a directory into a dictionary."""
    folder = Path(data_directory)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Chat directory not found: {folder}")

    txt_files = sorted(folder.glob("*.txt"))
    iterator = tqdm(txt_files, desc="Loading chats") if tqdm else txt_files
    return {txt_file.stem: read_whatsapp_chat(txt_file) for txt_file in iterator}


def build_text_sequence(
    all_chats: dict[str, pd.DataFrame], separator: str = " "
) -> str:
    """Join all parsed message texts across chat DataFrames into a single sequence."""
    chunks: list[str] = []
    for df in all_chats.values():
        if not df.empty and "message" in df.columns:
            messages = df["message"].dropna().astype(str).str.strip()
            non_empty = [msg for msg in messages if msg]
            if non_empty:
                chunks.append(separator.join(non_empty))
    return separator.join(chunks)


def load_or_build_sequence(
    data_directory: Path | str,
    combined_text_path: Path,
) -> tuple[str, dict[str, pd.DataFrame]]:
    """Load pre-saved combined_text.txt if present, otherwise parse chats and save it."""
    all_chats: dict[str, pd.DataFrame] = {}
    if combined_text_path.exists():
        text_sequence = combined_text_path.read_text(encoding="utf-8")
        return text_sequence, all_chats

    all_chats = load_all_chats(data_directory)
    text_sequence = build_text_sequence(all_chats)
    combined_text_path.parent.mkdir(parents=True, exist_ok=True)
    combined_text_path.write_text(text_sequence, encoding="utf-8")
    return text_sequence, all_chats


def train_and_save_tokenizer(
    text_sequence: str,
    vocab_size: int = 1024,
    tokenizer_prefix: Path = Path("../output/tokenizer/my_tokenizer"),
) -> BasicTokenizer:
    """Train BasicTokenizer, attach fine-tuning special tokens, and save to disk."""
    if not text_sequence:
        raise ValueError("Cannot train tokenizer on an empty text_sequence.")

    tokenizer = BasicTokenizer()
    tokenizer.train(text_sequence, vocab_size=vocab_size, verbose=True)

    # Register special tokens after the highest existing vocab ID
    max_vocab_id = max(tokenizer.vocab.keys())
    tokenizer.special_tokens = {
        "<|startoftext|>": max_vocab_id + 1,
        "<|separator|>": max_vocab_id + 2,
        "<|endoftext|>": max_vocab_id + 3,
        "<|unk|>": max_vocab_id + 4,
        "<|padding|>": max_vocab_id + 5,
    }

    tokenizer_prefix.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(file_prefix=str(tokenizer_prefix))
    return tokenizer


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    data_directory = Path(
        r"C:/Users/DELL/Desktop/Train_Your_Language_Model_Course/data"
    )
    combined_text_path = (script_dir / "../output/combined_text.txt").resolve()
    tokenizer_prefix = (script_dir / "../output/tokenizer/my_tokenizer").resolve()

    text_sequence, all_chats = load_or_build_sequence(
        data_directory, combined_text_path
    )
    print(f"Sequence length (characters): {len(text_sequence)}")

    vocab_size = 1024
    tokenizer = train_and_save_tokenizer(
        text_sequence=text_sequence,
        vocab_size=vocab_size,
        tokenizer_prefix=tokenizer_prefix,
    )

    vocab = tokenizer.vocab
    print(
        f"Base vocab size: {len(vocab)} | Special tokens: {len(tokenizer.special_tokens)}"
    )

    # Sample encode/decode check
    sample_text = "Hindi"
    encoded_sample = tokenizer.encode(sample_text)
    print(f"Encoded '{sample_text}': {encoded_sample}")
    sample_ids = [702, 310, 346, 115]
    valid_ids = [token_id for token_id in sample_ids if token_id in vocab]
    if len(valid_ids) == len(sample_ids):
        print(f"Decoded {sample_ids}: {tokenizer.decode(sample_ids)!r}")
    else:
        print(
            f"Sample IDs {sample_ids} exceed current vocab size ({len(vocab)}); "
            f"decoded valid IDs {valid_ids}: {tokenizer.decode(valid_ids)!r}"
        )

    encoded_sequence = tokenizer.encode(text_sequence)
    print(f"Total encoded tokens in sequence: {len(encoded_sequence)}")
    print(f"Tokenizer saved with prefix: {tokenizer_prefix}")
