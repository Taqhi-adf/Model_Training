from pathlib import Path
import json
import sys
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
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
        """Decoder-only Transformer language model with optional ignore_index for loss."""

        def __init__(
            self,
            vocab_size: int,
            block_size: int = 1024,
            n_embd: int = 512,
            n_head: int = 8,
            n_layer: int = 8,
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

        @torch.no_grad()
        def advanced_generation(
            self,
            input_tokens: torch.Tensor,
            max_new_tokens: int = 1,
            temperature: float = 0.9,
            top_k: Optional[int] = 50,
            top_p: Optional[float] = None,
        ) -> torch.Tensor:
            for _ in range(max_new_tokens):
                cropped_input = input_tokens[:, -self.block_size :]
                logits, _ = self(cropped_input)
                next_logits = logits[:, -1, :] / max(temperature, 1e-8)

                if top_k is not None and top_k > 0:
                    k_val = min(top_k, next_logits.size(-1))
                    top_vals, _ = torch.topk(next_logits, k=k_val, dim=-1)
                    cutoff = top_vals[:, -1].unsqueeze(-1)
                    next_logits = torch.where(
                        next_logits < cutoff,
                        torch.full_like(next_logits, float("-inf")),
                        next_logits,
                    )

                probs = F.softmax(next_logits, dim=-1)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(
                        probs, descending=True, dim=-1
                    )
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_mask = cumulative_probs > top_p
                    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                    sorted_mask[..., 0] = False
                    probs = probs.scatter(
                        -1, sorted_indices, sorted_probs.masked_fill(sorted_mask, 0.0)
                    )
                    probs = probs / probs.sum(dim=-1, keepdim=True)

                idx_next = torch.multinomial(probs, num_samples=1)
                input_tokens = torch.cat((input_tokens, idx_next), dim=1)
            return input_tokens


BLOCK_SIZE = 1024
N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.2
BATCH_SIZE = 8
MAX_ITERS = 50
EVAL_INTERVAL = 5
SAVE_INTERVAL = 20
LEARNING_RATE = 1e-4
TRAIN_SPLIT_RATIO = 0.95
SEED = 3647

SYSTEM_MESSAGE = (
    "سميتك بودماغ صاوبك عماد الصاديق باش تعاون الناس بالإجابة على الأسئلة ديالهوم. "
    "حاول تكون ضريف معاهم، جاوبهم بلطف، او الى شي حد بانلك معصب اولا كيخسر فالهضرة حاول أنك تهدنو او متعصبش عليه."
)

TURN_TOKENS = {
    "start": "<|start_turn|>",
    "end": "<|end_turn|>",
    "separator": "<|separator|>",
    "eos": "<|endoftext|>",
}


def load_conversations(file_path: Path) -> List[List[Dict[str, Any]]]:
    """Load list of conversations from supervised_fine_tuning.json."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Supervised fine-tuning file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(
            "Expected supervised_fine_tuning.json to contain a list of conversations."
        )
    return data


def load_tokenizer(model_file: Path) -> RegexTokenizer:
    """Load trained RegexTokenizer from disk."""
    if not model_file.exists() or not model_file.is_file():
        raise FileNotFoundError(f"Tokenizer model file not found: {model_file}")
    tokenizer = RegexTokenizer()
    tokenizer.load(model_file=str(model_file))
    return tokenizer


def get_vocab_size(tokenizer: RegexTokenizer) -> int:
    """Return total vocabulary size including special tokens."""
    return len(tokenizer.vocab) + len(tokenizer.special_tokens)


def check_max_conversation_tokens(
    conversations: List[List[Dict[str, Any]]],
    tokenizer: RegexTokenizer,
    block_size: int,
) -> int:
    """Check maximum raw token count across conversations and warn if any exceed block_size."""
    max_tokens = 0
    for idx, conversation in enumerate(conversations):
        concatenated = "".join(
            f"{msg.get('content', '')}\n"
            for msg in conversation
            if isinstance(msg, dict)
        )
        token_count = len(tokenizer.encode(concatenated))
        max_tokens = max(max_tokens, token_count)
        if token_count > block_size:
            print(
                f"Warning: Conversation {idx} token length ({token_count}) exceeds block_size ({block_size})."
            )
    return max_tokens


def format_message(
    message: Dict[str, Any], turn_tokens: Dict[str, str] = TURN_TOKENS
) -> str:
    """Format a single role/content dict using special turn delimiters."""
    role = message["role"]
    content = message["content"]
    return f"{turn_tokens['start']}{role}{turn_tokens['separator']}{content}{turn_tokens['end']}"


def build_qa_token_sequences(
    conversations: List[List[Dict[str, Any]]],
    tokenizer: RegexTokenizer,
    system_message: str,
    turn_tokens: Dict[str, str] = TURN_TOKENS,
) -> List[List[int]]:
    """Build cumulative multi-turn sequences ending on each assistant response + EOS."""
    fine_tuning_data: List[List[int]] = []
    formatted_system = format_message(
        {"role": "system", "content": system_message}, turn_tokens
    )

    for conversation in conversations:
        concatenated_messages = ""
        for message in conversation:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role == "user":
                if len(concatenated_messages) == 0:
                    concatenated_messages += formatted_system
                concatenated_messages += format_message(message, turn_tokens)
            elif role == "assistant":
                concatenated_messages += format_message(message, turn_tokens)
                encoded_message = tokenizer.encode(
                    text=concatenated_messages + turn_tokens["eos"],
                    allowed_special="all",
                )
                fine_tuning_data.append(encoded_message)

    return fine_tuning_data


def apply_padding_to_data(
    data: List[List[int]],
    max_sequence_length: int,
    padding_token: int,
) -> torch.Tensor:
    """Right-pad token sequences to max_sequence_length."""
    if not data:
        return torch.empty((0, max_sequence_length), dtype=torch.long)

    tensors: List[torch.Tensor] = []
    for seq in data:
        tensor = torch.tensor(seq, dtype=torch.long)
        pad_len = max(0, max_sequence_length - len(tensor))
        padded_tensor = F.pad(tensor, pad=(0, pad_len), value=padding_token)[
            :max_sequence_length
        ]
        tensors.append(padded_tensor)
    return torch.stack(tensors)


class FineTuningDataset(Dataset):
    """Dataset yielding (input_tokens, masked_target_tokens) pairs for assistant-only loss."""

    def __init__(
        self,
        data: torch.Tensor,
        tokenizer: RegexTokenizer,
        padding_token: int,
        assistant_header: str = "<|start_turn|>assistant<|separator|>",
    ) -> None:
        self.data = data  # shape: (num_samples, seq_len)
        self.padding_token = padding_token
        self.assistant_turn_tokens = torch.tensor(
            tokenizer.encode(assistant_header, allowed_special="all"),
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.data)

    def apply_mask_to_target(self, y: torch.Tensor) -> torch.Tensor:
        """Mask tokens up through the final assistant turn header (requires right padding)."""
        sublist_len = len(self.assistant_turn_tokens)
        if sublist_len == 0 or len(y) < sublist_len:
            return y

        target_header = self.assistant_turn_tokens.to(y.device)
        last_occurrence = -1
        for i in range(len(y) - sublist_len + 1):
            if torch.equal(y[i : i + sublist_len], target_header):
                last_occurrence = i + sublist_len - 1

        if last_occurrence != -1:
            y[: last_occurrence + 1] = self.padding_token

        return y

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[index]
        x = sample
        padding_tensor = torch.tensor(
            [self.padding_token], dtype=sample.dtype, device=sample.device
        )
        y = torch.cat((sample[1:], padding_tensor), dim=0)
        masked_y = self.apply_mask_to_target(y)
        return x, masked_y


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
        losses = torch.zeros(len(loader))
        for i, (x_batch, y_batch) in enumerate(loader):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            _, loss = model(x_batch, y_batch)
            losses[i] = loss.item()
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
    """Save model weights, optimizer state, epoch, and loss to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    torch.save(checkpoint, file_path)


def strip_compiled_prefix(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remove `_orig_mod.` prefixes if present in checkpoint state_dict."""
    return {
        key.replace("_orig_mod.", "", 1) if key.startswith("_orig_mod.") else key: value
        for key, value in state_dict.items()
    }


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


def get_input_tokens(
    turns: List[Dict[str, str]],
    tokenizer: RegexTokenizer,
    block_size: int,
    device: torch.device,
    turn_tokens: Dict[str, str] = TURN_TOKENS,
) -> torch.Tensor:
    """Format conversation turns and return prompt token tensor cropped to block_size."""
    formatted_input = ""
    for turn in turns:
        role = turn["role"]
        content = turn["content"]
        formatted_input += f"{turn_tokens['start']}{role}{turn_tokens['separator']}{content}{turn_tokens['end']}"
    formatted_input += f"{turn_tokens['start']}assistant{turn_tokens['separator']}"

    token_ids = tokenizer.encode(formatted_input, allowed_special="all")[-block_size:]
    return torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)


def get_generated_message(
    input_tokens: torch.Tensor,
    model: nn.Module,
    tokenizer: RegexTokenizer,
    block_size: int,
    temperature: float = 0.9,
    top_k: int = 50,
    max_steps: int = 512,
) -> str:
    """Generate assistant response token-by-token until <|endoftext|> or <|end_turn|>."""
    model_answer = ""
    eos_id = tokenizer.special_tokens.get("<|endoftext|>")
    end_turn_id = tokenizer.special_tokens.get("<|end_turn|>")

    model.eval()
    with torch.no_grad():
        for _ in range(max_steps):
            cropped_input = input_tokens[:, -block_size:]
            if hasattr(model, "advanced_generation"):
                output_tokens = model.advanced_generation(
                    input_tokens=cropped_input,
                    max_new_tokens=1,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=None,
                )
            else:
                output_tokens = model.generate(
                    input_tokens=cropped_input, max_new_tokens=1
                )

            last_generated_token = output_tokens[0, -1].item()
            if (eos_id is not None and last_generated_token == eos_id) or (
                end_turn_id is not None and last_generated_token == end_turn_id
            ):
                break

            input_tokens = torch.cat((input_tokens, output_tokens[:, -1:]), dim=1)
            model_answer += tokenizer.decode([last_generated_token])

            if output_tokens.shape[1] > block_size:
                break

    return model_answer


def main() -> None:
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = Path(__file__).resolve().parent
    data_path = (script_dir / "../data/supervised_fine_tuning.json").resolve()
    tokenizer_path = (
        script_dir / "../output/tokenizer/darija_tokenizer.model"
    ).resolve()
    base_checkpoint_path = (
        script_dir / "../output/pre_training/base/epoch_5.pth"
    ).resolve()
    run_dir = (script_dir / "../output/fine_tuning/qa/base/run_3").resolve()
    final_checkpoint_path = run_dir / f"checkpoint_{MAX_ITERS - 1}.pth"
    loss_plot_path = run_dir / "loss_curve.png"

    # 1. Load data & tokenizer
    conversations = load_conversations(data_path)
    print(f"Loaded conversations: {len(conversations)}")

    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = get_vocab_size(tokenizer)
    padding_token = tokenizer.special_tokens["<|padding|>"]

    # 2. Check max token length
    max_tokens = check_max_conversation_tokens(
        conversations, tokenizer, block_size=BLOCK_SIZE
    )
    print(f"Max conversation tokens: {max_tokens}")

    # 3. Format & tokenize QA sequences
    fine_tuning_data = build_qa_token_sequences(
        conversations=conversations,
        tokenizer=tokenizer,
        system_message=SYSTEM_MESSAGE,
        turn_tokens=TURN_TOKENS,
    )
    print(f"Total QA sequences: {len(fine_tuning_data)}")
    if len(fine_tuning_data) > 0:
        print("Decoded sequence 0:")
        print(tokenizer.decode(fine_tuning_data[0]))
    if len(fine_tuning_data) > 1:
        print("Decoded sequence 1:")
        print(tokenizer.decode(fine_tuning_data[1]))

    max_sequence_length = max((len(seq) for seq in fine_tuning_data), default=1)
    if max_sequence_length > BLOCK_SIZE:
        print(
            f"Warning: max_sequence_length ({max_sequence_length}) exceeds BLOCK_SIZE ({BLOCK_SIZE})."
        )
    print(f"Max sequence length: {max_sequence_length}")

    # 4. Pad & split into train/val tensors
    padded_tensor = apply_padding_to_data(
        data=fine_tuning_data,
        max_sequence_length=max_sequence_length,
        padding_token=padding_token,
    )
    print(f"Padded tensor shape: {tuple(padded_tensor.shape)}")

    split_index = int(TRAIN_SPLIT_RATIO * len(padded_tensor))
    train_data_split = padded_tensor[:split_index]
    val_data_split = padded_tensor[split_index:]
    print(
        f"Split shapes -> train: {tuple(train_data_split.shape)}, val: {tuple(val_data_split.shape)}"
    )

    # 5. Build DataLoaders with target masking
    train_dataset = FineTuningDataset(
        data=train_data_split,
        tokenizer=tokenizer,
        padding_token=padding_token,
    )
    val_dataset = FineTuningDataset(
        data=val_data_split,
        tokenizer=tokenizer,
        padding_token=padding_token,
    )

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    if len(train_loader) > 0:
        sample_x, sample_y = next(iter(train_loader))
        print(
            f"Train batch shapes -> x: {tuple(sample_x.shape)}, y: {tuple(sample_y.shape)}"
        )
    if len(val_loader) > 0:
        val_x, val_y = next(iter(val_loader))
        print(f"Val batch shapes -> x: {tuple(val_x.shape)}, y: {tuple(val_y.shape)}")

    # 6. Create model & load base checkpoint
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

    if base_checkpoint_path.exists():
        checkpoint = torch.load(
            base_checkpoint_path, map_location=device, weights_only=True
        )
        model.load_state_dict(strip_compiled_prefix(checkpoint["model_state_dict"]))
        print(f"Loaded base checkpoint: {base_checkpoint_path}")
    else:
        print(
            f"Warning: Base checkpoint not found at {base_checkpoint_path}; starting fresh."
        )

    greeting_tokens = torch.tensor(
        tokenizer.encode("السلام لباس عليك", allowed_special="all"),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        greeting_out = model.generate(input_tokens=greeting_tokens, max_new_tokens=100)
    print("\nBase model sample:")
    print(tokenizer.decode(greeting_out[0].tolist()))

    # 7. Training loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    train_losses: List[float] = []
    val_losses: List[float] = []
    last_loss = float("nan")

    model.train()
    for iteration in range(MAX_ITERS):
        for batch_idx, (x_batch, y_batch) in enumerate(
            tqdm(train_loader, desc=f"Epoch {iteration}", total=len(train_loader))
        ):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            if batch_idx % EVAL_INTERVAL == 0 or batch_idx == len(train_loader) - 1:
                losses = estimate_loss(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                )
                print(
                    f"Epoch {iteration} / step {batch_idx}: "
                    f"train loss {losses['train']:.4f}, "
                    f"val loss {losses['val']:.4f}"
                )
                train_losses.append(losses["train"])
                val_losses.append(losses["val"])

            _, loss = model(x_batch, y_batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_loss = loss.item()

        if iteration % SAVE_INTERVAL == 0 or iteration == MAX_ITERS - 1:
            checkpoint_path = run_dir / f"checkpoint_{iteration}.pth"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=iteration,
                loss=last_loss,
                file_path=checkpoint_path,
            )

    plot_losses(train_losses, val_losses, save_path=loss_plot_path)

    # 8. Multi-turn inference from saved fine-tuned checkpoint
    if final_checkpoint_path.exists():
        ft_checkpoint = torch.load(
            final_checkpoint_path, map_location=device, weights_only=True
        )
        model.load_state_dict(strip_compiled_prefix(ft_checkpoint["model_state_dict"]))
        print(f"Loaded fine-tuned checkpoint for inference: {final_checkpoint_path}")

    turns: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_MESSAGE},
    ]
    prompts = [
        "شنو سميتك؟",
        "شحال من دقيقة كاينة فالنهار؟",
        "اللعز الله يحفضك.",
    ]

    for user_message in prompts:
        turns.append({"role": "user", "content": user_message})
        input_tokens = get_input_tokens(
            turns=turns,
            tokenizer=tokenizer,
            block_size=BLOCK_SIZE,
            device=device,
            turn_tokens=TURN_TOKENS,
        )
        model_answer = get_generated_message(
            input_tokens=input_tokens,
            model=model,
            tokenizer=tokenizer,
            block_size=BLOCK_SIZE,
            temperature=0.9,
            top_k=50,
        )
        turns.append({"role": "assistant", "content": model_answer})

    print("\nMulti-turn conversation:")
    for turn in turns:
        if turn["role"] == "user":
            print(f"You: {turn['content']}")
        elif turn["role"] == "assistant":
            print(f"Assistant: {turn['content']}")


if __name__ == "__main__":
    main()
