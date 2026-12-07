from pathlib import Path
import json
import sys
from typing import Any, Dict, List, Optional, Tuple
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


BLOCK_SIZE = 256
N_EMBD = 512
N_HEAD = 8
N_LAYER = 4
DROPOUT = 0.2
BATCH_SIZE = 64
MAX_ITERS = 20
EVAL_INTERVAL = 20
LEARNING_RATE = 6e-5
SEED = 3647


def _format_messages_list(messages: List[Any]) -> List[str]:
    """Convert a list of role/content message dicts into formatted turn strings."""
    formatted: List[str] = []
    for msg in messages:
        if isinstance(msg, str):
            formatted.append(msg)
        elif isinstance(msg, dict):
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", ""))
            if role in {"assistant", "bot", "model"}:
                formatted.append(f"<|startoftext|>Assistant{content}<|endoftext|>")
            elif content:
                formatted.append(f"<|startoftext|>{content}<|separator|>")
    return formatted


def _format_dict_record(record: Dict[str, Any]) -> List[str]:
    """Convert a dictionary record into formatted turn strings if possible."""
    if "text" in record and isinstance(record["text"], str):
        return [record["text"]]
    if "turn" in record and isinstance(record["turn"], str):
        return [record["turn"]]
    if {"you", "assistant"} <= record.keys():
        return [
            f"<|startoftext|>{record['you']}<|separator|>",
            f"<|startoftext|>Assistant{record['assistant']}<|endoftext|>",
        ]
    if {"prompt", "response"} <= record.keys():
        return [
            f"<|startoftext|>{record['prompt']}<|separator|>",
            f"<|startoftext|>Assistant{record['response']}<|endoftext|>",
        ]
    if {"instruction", "output"} <= record.keys():
        return [
            f"<|startoftext|>{record['instruction']}<|separator|>",
            f"<|startoftext|>Assistant{record['output']}<|endoftext|>",
        ]
    if "messages" in record and isinstance(record["messages"], list):
        return _format_messages_list(record["messages"])
    return []


def load_json_data(file_path: Path) -> List[str]:
    """Load list of formatted conversation turn strings from JSON."""
    if not file_path.exists():
        raise FileNotFoundError(f"Fine-tuning JSON file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        raw_data: Any = json.load(file)

    if isinstance(raw_data, dict):
        for key in ("data", "items", "conversations", "samples"):
            if key in raw_data and isinstance(raw_data[key], list):
                raw_data = raw_data[key]
                break

    if not isinstance(raw_data, list):
        raise ValueError(
            f"Expected a JSON list in {file_path}, got {type(raw_data).__name__}."
        )

    if all(isinstance(item, str) for item in raw_data):
        return raw_data

    converted: List[str] = []
    for item in raw_data:
        if isinstance(item, str):
            converted.append(item)
        elif isinstance(item, dict):
            converted.extend(_format_dict_record(item))
        elif isinstance(item, list):
            converted.extend(_format_messages_list(item))

    if converted:
        return converted

    sample_keys = (
        list(raw_data[0].keys())
        if raw_data and isinstance(raw_data[0], dict)
        else type(raw_data[0]).__name__
        if raw_data
        else "empty"
    )
    raise ValueError(
        f"Unsupported JSON structure in {file_path} (sample: {sample_keys}). "
        "Expected a list of strings, list of message lists, or records with text/you+assistant/prompt+response/messages."
    )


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


def find_turn_boundary_split_index(data: List[str], ratio: float = 0.95) -> int:
    """Scan backward from ratio split so training ends on an Assistant turn and validation starts on You."""
    if not data:
        return 0
    split_index = int(ratio * len(data))
    while split_index > 0 and not data[split_index - 1].startswith(
        "<|startoftext|>Assistant"
    ):
        split_index -= 1
    return split_index if split_index > 0 else int(ratio * len(data))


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
        self.data = data  # shape: (num_samples, block_size)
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
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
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


def decode_tokens_safely(tokenizer: RegexTokenizer, token_ids: List[int]) -> str:
    """Decode token IDs safely, supporting special tokens and avoiding crashes on invalid IDs."""
    special_lookup = {
        token_id: token_str for token_str, token_id in tokenizer.special_tokens.items()
    }
    chunks: List[str] = []
    regular_batch: List[int] = []

    def flush_regular() -> None:
        nonlocal regular_batch
        if not regular_batch:
            return
        try:
            chunks.append(tokenizer.decode(regular_batch))
        except ValueError:
            for tid in regular_batch:
                try:
                    chunks.append(tokenizer.decode([tid]))
                except ValueError:
                    chunks.append(f"<unk:{tid}>")
        regular_batch = []

    for tid in token_ids:
        if tid in special_lookup:
            flush_regular()
            chunks.append(special_lookup[tid])
        else:
            regular_batch.append(tid)

    flush_regular()
    return "".join(chunks)


@torch.no_grad()
def generate_chat_reply(
    model: nn.Module,
    tokenizer: RegexTokenizer,
    user_message: str,
    block_size: int,
    device: torch.device,
    max_tokens: int = 256,
) -> str:
    """Generate an assistant response until `<|endoftext|>` or max_tokens is reached."""
    prompt_text = f"<|startoftext|>{user_message}<|separator|>"
    input_tokens = torch.tensor(
        tokenizer.encode(prompt_text, allowed_special="all"),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    eos_token_id = tokenizer.special_tokens.get("<|endoftext|>")
    generated_ids: List[int] = []

    model.eval()
    for _ in range(max_tokens):
        cropped_input = input_tokens[:, -block_size:]
        logits, _ = model(cropped_input)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        next_token_id = int(next_token.item())

        if eos_token_id is not None and next_token_id == eos_token_id:
            break

        generated_ids.append(next_token_id)
        input_tokens = torch.cat((input_tokens, next_token), dim=1)

    return decode_tokens_safely(tokenizer, generated_ids)


def resolve_base_checkpoint(project_root: Path) -> Optional[Path]:
    """Find the base pre-training checkpoint if available."""
    candidates = [
        project_root / "output" / "pre_training" / "base" / "epoch_5.pth",
        project_root / "output" / "pre_training" / "run_4" / "epoch_5.pth",
        project_root / "output" / "pre_training" / "run_1" / "epoch_5.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    pretrain_dir = project_root / "output" / "pre_training"
    if pretrain_dir.exists():
        pth_files = sorted(pretrain_dir.rglob("*.pth"))
        if pth_files:
            return pth_files[-1]
    return None


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_json_path = PROJECT_ROOT / "data" / "supervised_fine_tuning.json"
    tokenizer_path = PROJECT_ROOT / "output" / "tokenizer" / "my_tokenizer.model"
    base_checkpoint_path = resolve_base_checkpoint(PROJECT_ROOT)
    fine_tune_dir = PROJECT_ROOT / "output" / "finetuning" / "run_3"
    loss_plot_path = fine_tune_dir / "loss_curve.png"

    # 1. Load data & tokenizer
    data = load_json_data(data_json_path)
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)
    padding_token = tokenizer.special_tokens["<|padding|>"]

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

    train_turns = combine_turns(
        tokenized_data[:split_index],
        block_size=BLOCK_SIZE,
        should_trim_long_sequences=True,
    )
    val_turns = combine_turns(
        tokenized_data[split_index:],
        block_size=BLOCK_SIZE,
        should_trim_long_sequences=True,
    )
    print(f"Train turns: {len(tokenized_data[:split_index])} -> {len(train_turns)}")
    print(f"Val turns: {len(tokenized_data[split_index:])} -> {len(val_turns)}")

    # 4. Pad and create DataLoaders
    train_data_tensor = apply_padding_to_data(
        train_turns, block_size=BLOCK_SIZE, padding_token=padding_token
    )
    val_data_tensor = apply_padding_to_data(
        val_turns, block_size=BLOCK_SIZE, padding_token=padding_token
    )
    print(
        f"Padded tensor shapes -> train: {tuple(train_data_tensor.shape)}, val: {tuple(val_data_tensor.shape)}"
    )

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
        block_size=BLOCK_SIZE,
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

    if base_checkpoint_path is not None and base_checkpoint_path.exists():
        checkpoint = torch.load(
            base_checkpoint_path, map_location=device, weights_only=True
        )
        state_dict = strip_compiled_prefix(checkpoint["model_state_dict"])
        model.load_state_dict(state_dict)
        print(f"Loaded base checkpoint from: {base_checkpoint_path}")
    else:
        print(
            "Warning: Base checkpoint not found under output/pre_training; starting from initialized weights."
        )

    # Quick generation check before fine-tuning
    pre_prompt = torch.tensor(
        tokenizer.encode("romanized Hindi ", allowed_special="all"),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        pre_out = model.generate(input_tokens=pre_prompt, max_new_tokens=100)
    print("\nPre-fine-tune generation:")
    print(decode_tokens_safely(tokenizer, pre_out[0].tolist()))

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
    user_message = "romanized Hindi"
    model_answer = generate_chat_reply(
        model=model,
        tokenizer=tokenizer,
        user_message=user_message,
        block_size=BLOCK_SIZE,
        device=device,
    )
    print(f"\nYou: {user_message}")
    print(f"Assistant: {model_answer}")


if __name__ == "__main__":
    main()
