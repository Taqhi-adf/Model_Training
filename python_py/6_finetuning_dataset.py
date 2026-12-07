from pathlib import Path


def load_fine_tuning_lines(
    file_path: Path | str = Path(
        r"C:\Users\DELL\Desktop\Model_Training\data\DummyData.txt"
    ),
    strip_empty: bool = False,
) -> list[str]:
    """Read lines from the fine-tuning dataset file."""
    path = Path(file_path)
    if not path.is_absolute():
        script_dir = Path(__file__).resolve().parent
        path = (script_dir / path).resolve()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Fine-tuning file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    if strip_empty:
        return [line.strip() for line in lines if line.strip()]
    return lines


def main() -> None:
    file_path = Path(r"C:\Users\DELL\Desktop\Model_Training\data\DummyData.txt")
    lines = load_fine_tuning_lines(file_path=file_path, strip_empty=False)
    non_empty_lines = [line.strip() for line in lines if line.strip()]
    total_chars = sum(len(line) for line in lines)

    print(f"Total lines: {len(lines)}")
    print(f"Non-empty lines: {len(non_empty_lines)}")
    print(f"Total characters: {total_chars}")
    if non_empty_lines:
        print(f"Sample first line: {non_empty_lines[0]!r}")


if __name__ == "__main__":
    main()
