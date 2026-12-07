from pathlib import Path
import shutil
import sys
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

# Ensure repository root is on sys.path so `minbpe` and `transformer` can be imported.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minbpe import BasicTokenizer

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
            block_size: int = 256,
            n_embd: int = 512,
            n_head: int = 8,
            n_layer: int = 4,
            dropout: float = 0.2,
            device: str = "cpu",
        ) -> None:
            super().__init__()
            self.block_size = block_size
            self.device = device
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


# Hyperparameters configured for smooth loss tracking across evaluation steps
BLOCK_SIZE = 256
N_EMBD = 512
N_HEAD = 8
N_LAYER = 4
DROPOUT = 0.2
BATCH_SIZE = 32
MAX_ITERS = 26
EVAL_INTERVAL = 1
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
SEED = 3647
USE_TORCH_COMPILE = False


def load_tokenizer(model_file: Path) -> BasicTokenizer:
    """Load trained BasicTokenizer from disk."""
    if not model_file.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {model_file}")
    tokenizer = BasicTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def get_vocab_size(tokenizer: BasicTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


def resolve_block_size(desired_block_size: int, train_len: int, val_len: int) -> int:
    """Ensure block_size fits both train and validation splits."""
    max_valid = min(desired_block_size, train_len - 1, val_len - 1)
    if max_valid < 1:
        raise ValueError(
            f"Dataset splits are too small to form training pairs "
            f"(train_len={train_len}, val_len={val_len}). Add more text to combined_text.txt."
        )
    return max_valid


def maybe_compile_model(model: nn.Module, device: str) -> nn.Module:
    """Compile model only when supported and requested."""
    if not USE_TORCH_COMPILE or device != "cuda":
        return model
    if shutil.which("cl") is None and shutil.which("gcc") is None:
        print("Skipping torch.compile (no C/C++ compiler found); running eager model.")
        return model
    try:
        return torch.compile(model)
    except Exception as exc:
        print(f"Skipping torch.compile ({exc}); running eager model.")
        return model


class TextDataset(Dataset):
    """Sliding-window token sequence dataset for next-token prediction."""

    def __init__(self, data: torch.Tensor, block_size: int) -> None:
        if len(data) <= block_size:
            raise ValueError(
                f"Data length ({len(data)}) must be greater than block_size ({block_size})."
            )
        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[index : index + self.block_size]
        y = self.data[index + 1 : index + self.block_size + 1]
        return x, y


def get_dataloaders(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str | torch.device,
) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders."""
    target_device = torch.device(device)
    train_dataset = TextDataset(train_data.to(target_device), block_size)
    val_dataset = TextDataset(val_data.to(target_device), block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    eval_iters: int,
) -> Dict[str, float]:
    """Estimate mean cross-entropy loss across train and validation batches."""
    output: Dict[str, float] = {}
    model.eval()

    for split, loader in (("train", train_loader), ("val", val_loader)):
        steps = min(eval_iters, len(loader))
        losses = torch.zeros(steps)
        for i, (x_batch, y_batch) in enumerate(loader):
            if i >= steps:
                break
            _, loss = model(x_batch, y_batch)
            losses[i] = loss.item()
        output[split] = losses.mean().item() if steps > 0 else float("nan")

    model.train()
    return output


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    file_path: Path,
) -> None:
    """Save model and optimizer state dictionary to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, file_path)


def plot_losses(
    train_losses: list[float], val_losses: list[float], save_path: Optional[Path] = None
) -> None:
    """Plot training and validation losses over evaluation steps."""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss", marker="o")
    plt.plot(val_losses, label="Validation Loss", marker="o")
    plt.xlabel("Evaluation Step")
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
    device = "cuda" if torch.cuda.is_available() else "cpu"

    script_dir = Path(__file__).resolve().parent
    tokenizer_path = (script_dir / "../output/tokenizer/my_tokenizer.model").resolve()
    combined_text_path = (script_dir / "../output/combined_text.txt").resolve()
    checkpoint_dir = (script_dir / "../output/pre_training/run_4").resolve()
    loss_plot_path = checkpoint_dir / "loss_curve.png"

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)

    if not combined_text_path.exists():
        raise FileNotFoundError(f"Combined text file not found: {combined_text_path}")
    text_sequence = combined_text_path.read_text(encoding="utf-8")
    encoded_text_sequence = tokenizer.encode(text_sequence)
    print(f"Encoded token count: {len(encoded_text_sequence)}")

    data = torch.tensor(encoded_text_sequence, dtype=torch.long)
    split_index = int(0.9 * len(data))
    train_data = data[:split_index]
    val_data = data[split_index:]

    effective_block_size = resolve_block_size(
        desired_block_size=BLOCK_SIZE,
        train_len=len(train_data),
        val_len=len(val_data),
    )
    if effective_block_size < BLOCK_SIZE:
        print(
            f"Warning: train ({len(train_data)}) or val ({len(val_data)}) split is smaller "
            f"than BLOCK_SIZE ({BLOCK_SIZE}). Adjusting block_size to {effective_block_size}."
        )

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=effective_block_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        device=device,
    ).to(device)

    model = maybe_compile_model(model, device=device)

    param_millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Device: {device} | Vocab size: {vocab_size} | Parameters: {param_millions:.2f}M"
    )

    train_loader, val_loader = get_dataloaders(
        train_data=train_data,
        val_data=val_data,
        block_size=effective_block_size,
        batch_size=BATCH_SIZE,
        device=device,
    )
    sample_x, sample_y = next(iter(train_loader))
    print(
        f"Sample batch shapes -> x: {tuple(sample_x.shape)}, y: {tuple(sample_y.shape)}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train_losses: list[float] = []
    val_losses: list[float] = []
    last_loss = float("nan")

    model.train()
    for iteration in range(MAX_ITERS):
        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            if batch_idx % EVAL_INTERVAL == 0 or batch_idx == len(train_loader) - 1:
                losses = estimate_loss(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    eval_iters=min(EVAL_ITERS, len(val_loader)),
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

        checkpoint_path = checkpoint_dir / f"checkpoint_{iteration}.pth"
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=iteration,
            loss=last_loss,
            file_path=checkpoint_path,
        )
        print(f"Saved checkpoint to: {checkpoint_path}")

    plot_losses(train_losses, val_losses, save_path=loss_plot_path)

    prompt = "Hindi"
    prompt_tokens = torch.tensor(
        tokenizer.encode(prompt), dtype=torch.long, device=device
    ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        generated_tokens = model.generate(
            input_tokens=prompt_tokens, max_new_tokens=100
        )

    decoded_output = tokenizer.decode(generated_tokens[0].tolist())
    print("\nGenerated sample:")
    print(decoded_output)


if __name__ == "__main__":
    main()
