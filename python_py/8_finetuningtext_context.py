from pathlib import Path
import json
import sys
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

# Ensure repository root is on sys.path so `minbpe` and `transformer` can be imported.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import RegexTokenizer

try:
    from transformer.model import GPTLanguageModel
except ImportError:

    class Head(nn.Module):
        """One head of causal self-attention."""

        def __init__(
            self,
            head_size: int,
            n_embd: int,
            block_size: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, seq_len, _ = x.shape
            k = self.key(x)
            q = self.query(x)
            weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
            weights = weights.masked_fill(
                self.tril[:seq_len, :seq_len] == 0, float("-inf")
            )
            weights = F.softmax(weights, dim=-1)
            weights = self.dropout(weights)
            v = self.value(x)
            return weights @ v

    class MultiHeadAttention(nn.Module):
        """Multiple heads of causal self-attention in parallel."""

        def __init__(
            self,
            num_heads: int,
            head_size: int,
            n_embd: int,
            block_size: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.heads = nn.ModuleList(
                [
                    Head(
                        head_size, n_embd=n_embd, block_size=block_size, dropout=dropout
                    )
                    for _ in range(num_heads)
                ]
            )
            self.projection = nn.Linear(head_size * num_heads, n_embd)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.cat([head(x) for head in self.heads], dim=-1)
            return self.dropout(self.projection(out))

    class FeedForward(nn.Module):
        """Position-wise linear layer with ReLU activation."""

        def __init__(self, n_embd: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.ReLU(),
                nn.Linear(4 * n_embd, n_embd),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class Block(nn.Module):
        """Transformer block: self-attention followed by feed-forward network."""

        def __init__(
            self,
            n_embd: int,
            n_head: int,
            block_size: int,
            dropout: float,
        ) -> None:
            super().__init__()
            head_size = n_embd // n_head
            self.self_attention = MultiHeadAttention(
                num_heads=n_head,
                head_size=head_size,
                n_embd=n_embd,
                block_size=block_size,
                dropout=dropout,
            )
            self.feed_forward = FeedForward(n_embd=n_embd, dropout=dropout)
            self.layer_norm_1 = nn.LayerNorm(n_embd)
            self.layer_norm_2 = nn.LayerNorm(n_embd)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attention(self.layer_norm_1(x))
            x = x + self.feed_forward(self.layer_norm_2(x))
            return x

    class GPTLanguageModel(nn.Module):
        """Decoder-only Transformer language model with optional ignore_index for loss."""

        def __init__(
            self,
            vocab_size: int,
            block_size: int = 256,
            n_embd: int = 512,
            n_head: int = 8,
            n_layer: int = 4,
            dropout: float = 0.2,
            device: str | torch.device = "cpu",
            ignore_index: int = -100,
        ) -> None:
            super().__init__()
            self.block_size = block_size
            self.device = torch.device(device)
            self.ignore_index = ignore_index
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(
                *[
                    Block(
                        n_embd=n_embd,
                        n_head=n_head,
                        block_size=block_size,
                        dropout=dropout,
                    )
                    for _ in range(n_layer)
                ]
            )
            self.final_layer_norm = nn.LayerNorm(n_embd)
            self.final_linear_layer = nn.Linear(n_embd, vocab_size)
            self.apply(self._init_weights)

        def _init_weights(self, module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        def forward(
            self,
            input_tokens: torch.Tensor,
            targets: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            batch_size, seq_len = input_tokens.shape
            if seq_len > self.block_size:
                raise ValueError(
                    f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
                )
            token_embedding = self.token_embedding_table(input_tokens)
            positional_embedding = self.position_embedding_table(
                torch.arange(seq_len, device=input_tokens.device)
            )
            x = token_embedding + positional_embedding
            x = self.blocks(x)
            x = self.final_layer_norm(x)
            logits = self.final_linear_layer(x)

            loss: Optional[torch.Tensor] = None
            if targets is not None:
                _, _, channels = logits.shape
                loss = F.cross_entropy(
                    logits.view(batch_size * seq_len, channels),
                    targets.view(batch_size * seq_len),
                    ignore_index=self.ignore_index,
                )
            return logits, loss

        @torch.no_grad()
        def generate(
            self, input_tokens: torch.Tensor, max_new_tokens: int
        ) -> torch.Tensor:
            for _ in range(max_new_tokens):
                cropped_input = input_tokens[:, -self.block_size :]
                logits, _ = self(cropped_input)
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                input_tokens = torch.cat((input_tokens, idx_next), dim=1)
            return input_tokens


DEFAULT_BLOCK_SIZE = 256
N_EMBD = 512
N_HEAD = 8
N_LAYER = 4
DROPOUT = 0.2
BATCH_SIZE = 32
MAX_ITERS = 20
EVAL_INTERVAL = 5
LEARNING_RATE = 1e-4
SEED = 3647

SAMPLE_FINE_TUNING_DATA: List[str] = [
    "<|startoftext|>You: Salam labas 3lik<|separator|>",
    "<|startoftext|>Assistant: Labas hamdolillah, w nta labas 3lik?<|endoftext|>",
    "<|startoftext|>You: Shno smitek?<|separator|>",
    "<|startoftext|>Assistant: Ana assistant dyalek f had l-model.<|endoftext|>",
    "<|startoftext|>You: Fin sakn daba?<|separator|>",
    "<|startoftext|>Assistant: Ana f l-server daba, w nta?<|endoftext|>",
    "<|startoftext|>You: Wach kayn chi jadid lyoum?<|separator|>",
    "<|startoftext|>Assistant: Kolchi mzyan hamdolillah, bghiti nhedro f chi mawdou3?<|endoftext|>",
    "<|startoftext|>You: Chhal sa3a daba?<|separator|>",
    "<|startoftext|>Assistant: Ma 3ndich access l-waqt daba, walakin ila bghiti n3awnk f chi haja golha liya.<|endoftext|>",
    "<|startoftext|>You: Chokran bzaf 3la l-mosa3ada<|separator|>",
    "<|startoftext|>Assistant: Bla jmil, ila htajiti chi haja akhra ana hna.<|endoftext|>",
]


def resolve_or_create_data_json(primary_path: Path, project_root: Path) -> Path:
    """Locate existing fine-tuning JSON or create a starter file at primary_path."""
    if primary_path.exists():
        return primary_path

    candidate_paths = [
        project_root / "output" / "fine_tuning" / "fine_tuning.json",
        project_root / "output" / "data" / "fine_tuning.json",
        project_root / "data" / "supervised_fine_tuning.json",
        project_root / "data" / "fine_tuning.json",
        project_root / "fine_tuning.json",
    ]
    for candidate in candidate_paths:
        resolved = candidate.resolve()
        if resolved.exists():
            print(f"Using existing fine-tuning JSON found at: {resolved}")
            return resolved

    primary_path.parent.mkdir(parents=True, exist_ok=True)
    with primary_path.open("w", encoding="utf-8") as file:
        json.dump(SAMPLE_FINE_TUNING_DATA, file, ensure_ascii=False, indent=2)
    print(
        f"Created starter fine-tuning JSON at: {primary_path} "
        "(replace with your full dataset when ready)."
    )
    return primary_path


def resolve_tokenizer_path(primary_path: Path, project_root: Path) -> Path:
    """Locate trained tokenizer model file in output/tokenizer."""
    if primary_path.exists():
        return primary_path

    candidate_paths = [
        project_root / "output" / "tokenizer" / "my_tokenizer.model",
        project_root / "output" / "tokenizer" / "darija_tokenizer.model",
    ]
    tokenizer_dir = (project_root / "output" / "tokenizer").resolve()
    if tokenizer_dir.exists():
        candidate_paths.extend(sorted(tokenizer_dir.glob("*.model")))

    for candidate in candidate_paths:
        resolved = candidate.resolve()
        if resolved.exists():
            print(f"Using tokenizer model found at: {resolved}")
            return resolved

    return primary_path


def resolve_base_checkpoint_path(
    primary_path: Path, project_root: Path
) -> Optional[Path]:
    """Locate pre-training checkpoint if available."""
    if primary_path.exists():
        return primary_path

    candidate_paths = [
        project_root
        / "output"
        / "pre_training"
        / "run_4"
        / "base_model_checkpoint.pth",
        project_root
        / "output"
        / "pre_training"
        / "run_1"
        / "base_model_checkpoint.pth",
    ]
    for run_name in ("run_4", "run_1"):
        run_dir = (project_root / "output" / "pre_training" / run_name).resolve()
        if run_dir.exists():
            candidate_paths.extend(sorted(run_dir.glob("*.pth")))

    for candidate in candidate_paths:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    return None


def load_json_data(file_path: Path) -> List[str]:
    """Load list of formatted conversation turn strings from JSON."""
    if not file_path.exists():
        raise FileNotFoundError(f"Fine-tuning JSON file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        raise ValueError("Expected fine_tuning.json to contain a list of strings.")
    return data


def load_tokenizer(model_file: Path) -> RegexTokenizer:
    """Load trained RegexTokenizer from disk."""
    if not model_file.exists():
        raise FileNotFoundError(f"Tokenizer model file not found: {model_file}")
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


def get_padding_token(tokenizer: RegexTokenizer) -> int:
    """Return padding token ID, falling back safely if absent in special_tokens."""
    if "<|padding|>" in tokenizer.special_tokens:
        return tokenizer.special_tokens["<|padding|>"]
    if "<|endoftext|>" in tokenizer.special_tokens:
        return tokenizer.special_tokens["<|endoftext|>"]
    return 0


def safe_decode_tokens(tokenizer: RegexTokenizer, token_ids: List[int]) -> str:
    """Decode token IDs safely without raising ValueError on invalid or out-of-range IDs."""
    max_vocab_id = len(tokenizer.vocab) - 1
    inverse_special = getattr(tokenizer, "inverse_special_tokens", {})
    text_parts: List[str] = []

    for tid in token_ids:
        if 0 <= tid <= max_vocab_id:
            try:
                text_parts.append(tokenizer.decode([tid]))
            except ValueError:
                pass
        elif tid in inverse_special:
            text_parts.append(inverse_special[tid])

    return "".join(text_parts)


def infer_checkpoint_block_size(
    state_dict: Dict[str, torch.Tensor], fallback: int
) -> int:
    """Infer block_size from checkpoint position embeddings or tril buffer."""
    pos_key = "position_embedding_table.weight"
    if pos_key in state_dict and state_dict[pos_key].ndim == 2:
        return int(state_dict[pos_key].shape[0])

    for key, tensor in state_dict.items():
        if key.endswith(".tril") and tensor.ndim == 2:
            return int(tensor.shape[0])

    return fallback


def load_compatible_checkpoint(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
) -> None:
    """Load compatible weights, adapting position embeddings/tril if block_size differs."""
    model_state = model.state_dict()
    filtered_state: Dict[str, torch.Tensor] = {}

    for key, ckpt_tensor in state_dict.items():
        if key not in model_state:
            continue
        target_tensor = model_state[key]
        if ckpt_tensor.shape == target_tensor.shape:
            filtered_state[key] = ckpt_tensor.to(target_tensor.device)
        elif key == "position_embedding_table.weight" and ckpt_tensor.ndim == 2:
            copy_rows = min(ckpt_tensor.shape[0], target_tensor.shape[0])
            copy_cols = min(ckpt_tensor.shape[1], target_tensor.shape[1])
            updated = target_tensor.clone()
            updated[:copy_rows, :copy_cols] = ckpt_tensor[:copy_rows, :copy_cols].to(
                target_tensor.device
            )
            filtered_state[key] = updated
        elif key.endswith(".tril") and ckpt_tensor.ndim == 2:
            filtered_state[key] = torch.tril(
                torch.ones_like(target_tensor, device=target_tensor.device)
            )

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    if missing:
        print(f"Initialized new/unmatched parameters: {missing}")
    if unexpected:
        print(f"Ignored unexpected checkpoint keys: {unexpected}")


def find_turn_boundary_split_index(data: List[str], ratio: float = 0.95) -> int:
    """Scan backward from ratio split so training ends on an Assistant turn and validation starts on You."""
    if not data:
        return 0
    split_index = int(ratio * len(data))
    while split_index > 0 and not data[split_index - 1].startswith(
        "<|startoftext|>Assistant"
    ):
        split_index -= 1
    return split_index


def combine_turns(
    data: List[List[int]],
    block_size: int,
    should_trim_long_sequences: bool = True,
) -> List[List[int]]:
    """Pair consecutive You and Assistant token sequences up to block_size."""
    combined_turns_data: List[List[int]] = []
    for i in range(0, len(data) - 1, 2):
        you_message = data[i]
        assistant_message = data[i + 1]
        if not you_message or not assistant_message:
            continue

        final_message = you_message + assistant_message
        if len(final_message) > block_size and should_trim_long_sequences:
            final_message = final_message[-block_size:]
        elif len(final_message) > block_size:
            continue

        combined_turns_data.append(final_message)
    return combined_turns_data


def merge_conversation_turns(
    combined_data: List[List[int]],
    block_size: int,
) -> List[List[int]]:
    """Pack multiple turn pairs into single sequences while staying within block_size."""
    merged_data: List[List[int]] = []
    current_sequence: List[int] = []

    for sequence in combined_data:
        if len(current_sequence) + len(sequence) <= block_size:
            current_sequence.extend(sequence)
        else:
            if current_sequence:
                merged_data.append(current_sequence)
            current_sequence = sequence.copy()

    if current_sequence:
        merged_data.append(current_sequence)

    return merged_data


def apply_padding_to_data(
    data: List[List[int]],
    block_size: int,
    padding_token: int,
) -> torch.Tensor:
    """Right-pad variable-length token sequences to block_size."""
    if not data:
        return torch.empty((0, block_size), dtype=torch.long)

    tensors: List[torch.Tensor] = []
    for seq in data:
        tensor = torch.tensor(seq, dtype=torch.long)
        pad_len = max(0, block_size - len(tensor))
        padded_tensor = F.pad(tensor, pad=(0, pad_len), value=padding_token)[
            :block_size
        ]
        tensors.append(padded_tensor)
    return torch.stack(tensors)


class FineTuningDataset(Dataset):
    """Dataset yielding (input_tokens, shifted_target_tokens) pairs for fine-tuning."""

    def __init__(self, data: torch.Tensor, padding_token: int) -> None:
        self.data = data
        self.padding_token = padding_token

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[index]
        x = sample
        padding_tensor = torch.tensor(
            [self.padding_token], dtype=sample.dtype, device=sample.device
        )
        y = torch.cat((sample[1:], padding_tensor), dim=0)
        return x, y


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate mean loss across training and validation DataLoaders."""
    output: Dict[str, float] = {}
    model.eval()

    for split, loader in (("train", train_loader), ("val", val_loader)):
        if len(loader) == 0:
            output[split] = float("nan")
            continue
        losses: List[float] = []
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            _, loss = model(x_batch, y_batch)
            losses.append(loss.item())
        output[split] = sum(losses) / len(losses)

    model.train()
    return output


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    file_path: Path,
) -> None:
    """Save training checkpoint to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    checkpoint = {
        "epoch": epoch,
        "block_size": getattr(raw_model, "block_size", DEFAULT_BLOCK_SIZE),
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, file_path)


def plot_losses(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[Path] = None,
) -> None:
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Evaluation Step")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Over Time")
    plt.legend()
    plt.grid(True)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def strip_compiled_prefix(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remove `_orig_mod.` prefixes if a checkpoint was saved from a torch.compile model."""
    return {
        key.replace("_orig_mod.", "", 1) if key.startswith("_orig_mod.") else key: value
        for key, value in state_dict.items()
    }


def generate_chat_reply(
    model: nn.Module,
    tokenizer: RegexTokenizer,
    user_message: str,
    block_size: int,
    device: torch.device,
    max_tokens: int = 256,
) -> str:
    """Generate an assistant response until `<|endoftext|>` or block_size is reached."""
    prompt_text = f"<|startoftext|>{user_message}<|separator|>"
    input_tokens = torch.tensor(
        tokenizer.encode(prompt_text, allowed_special="all"),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    eos_token_id = tokenizer.special_tokens.get("<|endoftext|>")
    answer_chunks: List[str] = []

    raw_model = getattr(model, "_orig_mod", model)
    raw_model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            cropped_input = input_tokens[:, -block_size:]
            output_tokens = raw_model.generate(
                input_tokens=cropped_input, max_new_tokens=1
            )
            next_token_id = int(output_tokens[0, -1].item())
            if eos_token_id is not None and next_token_id == eos_token_id:
                break
            input_tokens = torch.cat((input_tokens, output_tokens[:, -1:]), dim=1)
            answer_chunks.append(safe_decode_tokens(tokenizer, [next_token_id]))
            if output_tokens.shape[1] > block_size:
                break

    return "".join(answer_chunks)


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = Path(__file__).resolve().parent
    data_json_path = resolve_or_create_data_json(
        primary_path=(
            script_dir / "../output/fine_tuning/data/fine_tuning.json"
        ).resolve(),
        project_root=PROJECT_ROOT,
    )
    tokenizer_path = resolve_tokenizer_path(
        primary_path=(script_dir / "../output/tokenizer/my_tokenizer.model").resolve(),
        project_root=PROJECT_ROOT,
    )
    base_checkpoint_path = resolve_base_checkpoint_path(
        primary_path=(
            script_dir / "../output/pre_training/base_model_checkpoint.pth"
        ).resolve(),
        project_root=PROJECT_ROOT,
    )
    fine_tune_dir = (script_dir / "../output/fine_tuning/run_1").resolve()
    loss_plot_path = fine_tune_dir / "loss_curve.png"

    # Load checkpoint early so block_size matches the pre-trained model
    checkpoint: Optional[Dict] = None
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    block_size = DEFAULT_BLOCK_SIZE

    if base_checkpoint_path is not None and base_checkpoint_path.exists():
        checkpoint = torch.load(
            base_checkpoint_path, map_location=device, weights_only=True
        )
        raw_state = checkpoint.get("model_state_dict", checkpoint)
        state_dict = strip_compiled_prefix(raw_state)
        ckpt_block = checkpoint.get("block_size") or infer_checkpoint_block_size(
            state_dict, fallback=DEFAULT_BLOCK_SIZE
        )
        if ckpt_block != DEFAULT_BLOCK_SIZE:
            print(
                f"Adjusting block_size from {DEFAULT_BLOCK_SIZE} to {ckpt_block} "
                "to match pre-training checkpoint."
            )
            block_size = ckpt_block

    # 1. Load data & tokenizer
    data = load_json_data(data_json_path)
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)
    padding_token = get_padding_token(tokenizer)

    # 2. Tokenize sequences
    tokenized_data = [tokenizer.encode(item, allowed_special="all") for item in data]
    if tokenized_data:
        print(f"First item token length: {len(tokenized_data[0])}")

    # 3. Split on conversation boundaries
    split_index = find_turn_boundary_split_index(data, ratio=0.95)
    raw_train_data = data[:split_index]
    raw_val_data = data[split_index:]

    if raw_train_data:
        print("Training set:")
        print(f"  Start message: {raw_train_data[0].split('<|separator|>')[0]}")
        print(f"  End message: {raw_train_data[-1].split('<|separator|>')[0]}")
    if raw_val_data:
        print("Validation set:")
        print(f"  Start message: {raw_val_data[0].split('<|separator|>')[0]}")
        print(f"  End message: {raw_val_data[-1].split('<|separator|>')[0]}")

    combined_train_data = combine_turns(
        data=tokenized_data[:split_index],
        block_size=block_size,
        should_trim_long_sequences=True,
    )
    combined_val_data = combine_turns(
        data=tokenized_data[split_index:],
        block_size=block_size,
        should_trim_long_sequences=True,
    )

    merged_train_data = merge_conversation_turns(
        combined_data=combined_train_data,
        block_size=block_size,
    )
    merged_val_data = merge_conversation_turns(
        combined_data=combined_val_data,
        block_size=block_size,
    )
    print(
        f"Merged train sequences: {len(combined_train_data)} -> {len(merged_train_data)}"
    )
    print(f"Merged val sequences: {len(combined_val_data)} -> {len(merged_val_data)}")

    # 4. Pad and create DataLoaders
    train_data_tensor = apply_padding_to_data(
        data=merged_train_data,
        block_size=block_size,
        padding_token=padding_token,
    )
    val_data_tensor = apply_padding_to_data(
        data=merged_val_data,
        block_size=block_size,
        padding_token=padding_token,
    )
    print(
        f"Padded tensor shapes -> train: {tuple(train_data_tensor.shape)}, val: {tuple(val_data_tensor.shape)}"
    )
    if len(train_data_tensor) > 0:
        print(f"Sample train row 0: {train_data_tensor[0][:16].tolist()}...")
    if len(val_data_tensor) > 0:
        print(f"Sample val row 0: {val_data_tensor[0][:16].tolist()}...")

    train_dataset = FineTuningDataset(
        data=train_data_tensor, padding_token=padding_token
    )
    val_dataset = FineTuningDataset(data=val_data_tensor, padding_token=padding_token)

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    if len(train_loader) > 0:
        sample_x, sample_y = next(iter(train_loader))
        print(
            f"Sample batch shapes -> x: {tuple(sample_x.shape)}, y: {tuple(sample_y.shape)}"
        )

    # 5. Load base model & checkpoint
    model = GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=block_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        device=device,
        ignore_index=padding_token,
    ).to(device)

    param_millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Device: {device} | Vocab size: {vocab_size} | Parameters: {param_millions:.2f}M"
    )

    if state_dict is not None:
        load_compatible_checkpoint(model=model, state_dict=state_dict)
        print(f"Loaded base checkpoint from: {base_checkpoint_path}")
    else:
        print(
            "Warning: Base checkpoint not found in output/pre_training; starting from initialized weights."
        )

    # Quick generation check before fine-tuning
    pre_prompt = torch.tensor(
        tokenizer.encode("Salam labas ", allowed_special="all"),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        pre_out = model.generate(input_tokens=pre_prompt, max_new_tokens=100)
    print("\nPre-fine-tune generation:")
    print(safe_decode_tokens(tokenizer, pre_out[0].tolist()))

    try:
        model = torch.compile(model)
    except Exception as exc:
        print(f"Skipping torch.compile ({exc}); running eager model.")

    # 6. Fine-tuning loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train_losses: List[float] = []
    val_losses: List[float] = []
    last_loss = float("nan")

    model.train()
    for iteration in range(MAX_ITERS):
        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            if batch_idx % EVAL_INTERVAL == 0 or batch_idx == len(train_loader) - 1:
                losses = estimate_loss(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                )
                train_losses.append(losses["train"])
                val_losses.append(losses["val"])
                print(
                    f"iteration {iteration} / step {batch_idx}: "
                    f"train loss {losses['train']:.4f}, "
                    f"val loss {losses['val']:.4f}"
                )

            _, loss = model(x_batch, y_batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_loss = loss.item()

        checkpoint_path = fine_tune_dir / f"checkpoint_{iteration}.pth"
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=iteration,
            loss=last_loss,
            file_path=checkpoint_path,
        )

    plot_losses(train_losses, val_losses, save_path=loss_plot_path)

    # 7. Test formatted chat inference
    user_message = "Salam labas 3lik"
    model_answer = generate_chat_reply(
        model=model,
        tokenizer=tokenizer,
        user_message=user_message,
        block_size=block_size,
        device=device,
    )
    print(f"\nYou: {user_message}")
    print(f"Assistant: {model_answer}")


if __name__ == "__main__":
    main()
