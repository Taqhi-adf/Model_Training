from pathlib import Path
import sys

# Ensure repository root is on sys.path so `minbpe` can be imported when running as a .py script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import RegexTokenizer

CORPUS_REL_PATH = Path("../data/AtlaSetCombined.txt")
TOKENIZER_PREFIX_REL_PATH = Path("../output/tokenizer/darija_tokenizer")
NUMBER_OF_CHARACTERS_TO_READ = 10_000_000
VOCAB_SIZE = 16_384


def load_text_sample(
    file_path: Path, max_chars: int = NUMBER_OF_CHARACTERS_TO_READ
) -> str:
    """Read up to `max_chars` characters from the text corpus to limit RAM usage."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {file_path}")
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")

    with file_path.open("r", encoding="utf-8") as f:
        return f.read(max_chars)


def train_regex_tokenizer(
    text_sequence: str,
    vocab_size: int = VOCAB_SIZE,
    tokenizer_prefix: Path = TOKENIZER_PREFIX_REL_PATH,
    verbose: bool = True,
) -> RegexTokenizer:
    """Train a RegexTokenizer, attach fine-tuning special tokens, and save to disk."""
    if not text_sequence:
        raise ValueError("Cannot train tokenizer on an empty text_sequence.")

    tokenizer = RegexTokenizer()
    tokenizer.train(text_sequence, vocab_size=vocab_size, verbose=verbose)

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


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    corpus_path = (script_dir / CORPUS_REL_PATH).resolve()
    tokenizer_prefix = (script_dir / TOKENIZER_PREFIX_REL_PATH).resolve()

    text_sequence = load_text_sample(
        file_path=corpus_path,
        max_chars=NUMBER_OF_CHARACTERS_TO_READ,
    )
    print(f"Loaded character sample length: {len(text_sequence)}")

    tokenizer = train_regex_tokenizer(
        text_sequence=text_sequence,
        vocab_size=VOCAB_SIZE,
        tokenizer_prefix=tokenizer_prefix,
        verbose=True,
    )

    vocab = tokenizer.vocab
    print(f"Vocabulary entries: {len(vocab)}")
    print(f"Special tokens: {tokenizer.special_tokens}")

    sample_text = "Salam labas"
    encoded_ids = tokenizer.encode(sample_text)
    print(f"Encoded '{sample_text}': {encoded_ids}")

    sample_decode_ids = [83, 1813, 3363, 32, 7312, 3770, 115]
    valid_ids = [token_id for token_id in sample_decode_ids if token_id in vocab]
    if len(valid_ids) == len(sample_decode_ids):
        print(f"Decoded {sample_decode_ids}: {tokenizer.decode(sample_decode_ids)!r}")
    else:
        print(
            f"Sample IDs {sample_decode_ids} exceed current vocab size ({len(vocab)}); "
            f"decoded valid IDs {valid_ids}: {tokenizer.decode(valid_ids)!r}"
        )

    print(f"Saved tokenizer with prefix: {tokenizer_prefix}")


if __name__ == "__main__":
    main()
