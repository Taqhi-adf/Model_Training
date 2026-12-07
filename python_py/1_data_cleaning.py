from pathlib import Path
import re
import pandas as pd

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

    return {
        txt_file.stem: read_whatsapp_chat(txt_file)
        for txt_file in sorted(folder.glob("*.txt"))
    }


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


if __name__ == "__main__":
    data_directory = Path(
        r"C:/Users/DELL/Desktop/Train_Your_Language_Model_Course/data"
    )
    all_chats = load_all_chats(data_directory)
    text_sequence = build_text_sequence(all_chats)

    print(f"Loaded {len(all_chats)} chat file(s): {list(all_chats.keys())}")
    print(f"Total characters in text_sequence: {len(text_sequence)}")
    if "DummyData" in all_chats:
        dummy_df = all_chats["DummyData"]
        print(dummy_df.head(10))
