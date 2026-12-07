import os
from pathlib import Path
from typing import Iterable, List
from datasets import DatasetDict, load_dataset
from huggingface_hub import login
from tqdm import tqdm

DATASET_NAME = "atlasia/Atlaset"
OUTPUT_REL_PATH = Path("../data/AtlaSetCombined.txt")


def authenticate_huggingface(token: str | None = None) -> None:
    """Authenticate with Hugging Face Hub if a token is provided or HF_TOKEN is set."""
    resolved_token = (
        token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if resolved_token:
        login(token=resolved_token)


def collect_split_texts(dataset: DatasetDict, split_names: Iterable[str]) -> List[str]:
    """Extract non-empty text strings across requested dataset splits."""
    collected: List[str] = []
    available_splits = list(dataset.keys())

    for split in split_names:
        if split not in available_splits:
            continue
        split_ds = dataset[split]
        if "text" not in split_ds.column_names:
            raise KeyError(
                f"Column 'text' not found in split '{split}'. "
                f"Available columns: {split_ds.column_names}"
            )
        for row in tqdm(split_ds["text"], desc=f"Reading {split}"):
            if isinstance(row, str) and row.strip():
                collected.append(row)
    return collected


def build_and_save_corpus(
    dataset_name: str = DATASET_NAME,
    output_path: Path = OUTPUT_REL_PATH,
    splits: Iterable[str] = ("train", "validation", "test"),
    separator: str = " ",
) -> str:
    """Download dataset splits, join into a single text sequence, and write to disk."""
    authenticate_huggingface()
    dataset = load_dataset(dataset_name)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected a DatasetDict for '{dataset_name}', got {type(dataset).__name__}."
        )

    texts = collect_split_texts(dataset=dataset, split_names=splits)
    combined_text = separator.join(texts)

    resolved_output = (
        output_path
        if output_path.is_absolute()
        else (Path(__file__).resolve().parent / output_path).resolve()
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(combined_text, encoding="utf-8")

    return combined_text


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / OUTPUT_REL_PATH).resolve()

    combined_text = build_and_save_corpus(
        dataset_name=DATASET_NAME,
        output_path=output_path,
        splits=("train", "validation", "test"),
        separator=" ",
    )
    print(f"Combined text length (characters): {len(combined_text)}")
    print(f"Saved combined text to: {output_path}")


if __name__ == "__main__":
    main()
