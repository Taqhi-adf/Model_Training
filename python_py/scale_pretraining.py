from pathlib import Path
import sys
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm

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
        """Decoder-only Transformer language model."""

        def __init__(
            self,
            vocab_size: int,
            block_size: int = 1024,
            n_embd: int = 512,
            n_head: int = 8,
            n_layer: int = 8,
            dropout: float = 0.2,
            device: str | torch.device = "cpu",
        ) -> None:
            super().__init__()
            self.block_size = block_size
            self.device = torch.device(device)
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


BLOCK_SIZE = 1024
N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.2
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
EVAL_INTERVAL = 3000
EVAL_ITERS = 1000
SAVE_INTERVAL = 10000
LEARNING_RATE = 3e-4
TRAIN_SPLIT_RATIO = 0.9
SEED = 3647


def load_tokenizer(model_file: Path) -> RegexTokenizer:
    """Load trained RegexTokenizer from disk."""
    if not model_file.exists() or not model_file.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {model_file}")
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


def load_memmap_data(npy_path: Path) -> np.memmap:
    """Load encoded token array as a read-only memory-mapped array."""
    if not npy_path.exists() or not npy_path.is_file():
        raise FileNotFoundError(f"Encoded dataset not found: {npy_path}")
    return np.load(npy_path, mmap_mode="r")


def get_batch_for_loss_estimation(
    split: str,
    data: np.memmap,
    split_index: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of block-aligned sequences from train or val split."""
    if split == "train":
        start_index, end_index = 0, split_index
    else:
        start_index, end_index = split_index, len(data)

    available_blocks = (end_index - start_index - 1) // block_size
    if available_blocks <= 0:
        raise ValueError(
            f"Not enough tokens in '{split}' split for block_size={block_size}."
        )

    sample_count = min(batch_size, available_blocks)
    block_indices = torch.randint(0, available_blocks, (sample_count,))

    x_list = []
    y_list = []
    for idx in block_indices.tolist():
        block_start = start_index + (idx * block_size)
        x_list.append(data[block_start : block_start + block_size])
        y_list.append(data[block_start + 1 : block_start + block_size + 1])

    x_batch = torch.from_numpy(np.asarray(x_list, dtype=np.int64)).to(device)
    y_batch = torch.from_numpy(np.asarray(y_list, dtype=np.int64)).to(device)
    return x_batch, y_batch


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    data: np.memmap,
    split_index: int,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> Dict[str, float]:
    """Estimate mean cross-entropy loss across random batches in train and val splits."""
    output: Dict[str, float] = {}
    model.eval()

    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch_for_loss_estimation(
                split=split,
                data=data,
                split_index=split_index,
                block_size=block_size,
                batch_size=batch_size,
                device=device,
            )
            _, loss = model(x, y)
            losses[k] = loss.item()
        output[split] = losses.mean().item()

    model.train()
    return output


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    file_path: Path,
) -> None:
    """Save model weights, optimizer state, epoch/step, and loss to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, file_path)


def plot_losses(
    train_losses: list[float],
    val_losses: list[float],
    save_path: Optional[Path] = None,
) -> None:
    """Plot training and validation loss curves over evaluation steps."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Evaluation Step")
    plt.ylim(bottom=0)
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss Over Time")
    plt.legend()
    plt.grid(True)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = Path(__file__).resolve().parent
    tokenizer_path = (
        script_dir / "../output/tokenizer/darija_tokenizer.model"
    ).resolve()
    encoded_data_path = (
        script_dir / "../output/encoded_data/encoded_atlaset.npy"
    ).resolve()
    checkpoint_dir = (script_dir / "../output/pre_training/run_1").resolve()
    loss_plot_path = checkpoint_dir / "loss_curve.png"

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        device=device,
    ).to(device)

    param_millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Device: {device} | Vocab size: {vocab_size} | Parameters: {param_millions:.2f}M"
    )

    data = load_memmap_data(encoded_data_path)
    print(f"Data shape: {data.shape}")

    split_index = int(TRAIN_SPLIT_RATIO * len(data))
    print(f"Split index: {split_index}")

    non_overlapping_blocks = (split_index - 1) // BLOCK_SIZE
    total_batches = non_overlapping_blocks // BATCH_SIZE

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    batches_processed = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    last_loss = float("nan")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for i in tqdm(
        range(0, non_overlapping_blocks, BATCH_SIZE),
        desc="Processing",
        total=total_batches,
    ):
        x_list = []
        y_list = []
        for j in range(BATCH_SIZE):
            block_idx = i + j
            if block_idx < non_overlapping_blocks:
                block_start = block_idx * BLOCK_SIZE
                x_list.append(data[block_start : block_start + BLOCK_SIZE])
                y_list.append(data[block_start + 1 : block_start + BLOCK_SIZE + 1])

        if not x_list:
            continue

        x_batch = torch.from_numpy(np.asarray(x_list, dtype=np.int64)).to(device)
        y_batch = torch.from_numpy(np.asarray(y_list, dtype=np.int64)).to(device)

        _, loss = model(x_batch, y_batch)
        scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS
        scaled_loss.backward()
        last_loss = loss.item()

        batches_processed += 1
        if batches_processed % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if batches_processed % EVAL_INTERVAL == 0:
            losses = estimate_loss(
                model=model,
                data=data,
                split_index=split_index,
                block_size=BLOCK_SIZE,
                batch_size=BATCH_SIZE,
                eval_iters=EVAL_ITERS,
                device=device,
            )
            print(
                f"Batch {batches_processed}: "
                f"train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )
            train_losses.append(losses["train"])
            val_losses.append(losses["val"])

        if batches_processed % SAVE_INTERVAL == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_{batches_processed}.pth"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=batches_processed,
                loss=last_loss,
                file_path=checkpoint_path,
            )

    if batches_processed % GRADIENT_ACCUMULATION_STEPS != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    final_checkpoint_path = checkpoint_dir / f"checkpoint_{batches_processed}.pth"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=batches_processed,
        loss=last_loss,
        file_path=final_checkpoint_path,
    )

    plot_losses(train_losses, val_losses, save_path=loss_plot_path)

    prompt = "ماهي الأسباب الرئيسية اللي خلاو الفرنسيين"
    input_tokens = torch.tensor(
        tokenizer.encode(prompt), dtype=torch.long, device=device
    ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        output = model.generate(input_tokens=input_tokens, max_new_tokens=100)

    print("\nGenerated sample:")
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
