import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, IterableDataset
from transformers import GPT2Tokenizer
from datasets import load_dataset

# ----------------------
# Config / Hyperparameters
# ----------------------
SEQ_LEN = 128
EMBED_DIM = 256
N_HEADS = 8
N_LAYERS = 12
BATCH_SIZE = 64
LR = 1e-4
NUM_EPOCHS = 2
BUFFER_SIZE = 1000
MAX_STEPS_PER_EPOCH = 2000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------
# Tokenizer
# ----------------------
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token
VOCAB_SIZE = tokenizer.vocab_size


# ----------------------
# Dataset
# ----------------------
class StreamingTextDataset(IterableDataset):
    def __init__(self, dataset, tokenizer, batch_size, seq_len, device, buffer_size=1000):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.buffer_size = buffer_size

    def _process_buffer(self, buffer):
        if not buffer:
            return
        eos_token = self.tokenizer.eos_token or ""
        random.shuffle(buffer)
        joined_text = eos_token.join(buffer)

        encodings = self.tokenizer(
            joined_text, add_special_tokens=False, return_tensors='pt')
        input_ids = encodings['input_ids'].squeeze(0)

        total_len = (input_ids.shape[0] // self.seq_len) * self.seq_len
        if total_len == 0:
            return
        input_ids = input_ids[:total_len].view(-1, self.seq_len)

        for i in range(0, input_ids.size(0), self.batch_size):
            batch = input_ids[i:i + self.batch_size].to(self.device)
            yield {'input_ids': batch}

    def __iter__(self):
        buffer = []
        for sample in self.dataset:
            buffer.append(sample['text'])
            if len(buffer) >= self.buffer_size:
                yield from self._process_buffer(buffer)
                buffer = []
        if buffer:
            yield from self._process_buffer(buffer)


# ----------------------
# Model
# ----------------------
class SwiGLU(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim * 2)
        self.proj = nn.Linear(hidden_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.silu = nn.SiLU()

    def forward(self, x):
        x_proj = self.fc(x)
        x_proj1, x_proj2 = x_proj.chunk(2, dim=-1)
        x = x_proj1 * self.silu(x_proj2)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class Transformer(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, 4 * embed_dim, dropout)

    def forward(self, x, attn_mask=None):
        x_norm1 = self.norm1(x)
        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1, attn_mask=attn_mask)
        x = x + attn_out

        x_norm2 = self.norm2(x)
        x = x + self.mlp(x_norm2)
        return x


class Model(nn.Module):
    def __init__(self, vocab_size, seq_len, embed_dim, n_heads, n_layers):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        self.blocks = nn.ModuleList([
            Transformer(embed_dim, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.head.weight = self.token_embed.weight  # weight tying

    def forward(self, idx):
        T = idx.size(1)
        x = self.token_embed(idx) + self.pos_embed[:, :T, :]
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(
            T).to(x.device)
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, prompt, tokenizer, max_new_tokens=100, seq_len=SEQ_LEN, k=20):
        self.eval()
        context = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        for _ in range(max_new_tokens):
            input = context[:, -seq_len:]
            logits = self.forward(input)
            logits = logits[:, -1, :]
            logits = self.top_k_logits(logits, k)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
        return tokenizer.decode(context[0], skip_special_tokens=True)

    @staticmethod
    def top_k_logits(logits, k=20):
        v, ix = torch.topk(logits, k)
        out = logits.clone()
        out[out < v[:, [-1]]] = -float('Inf')
        return out

    @staticmethod
    def top_p_logits(logits, p=0.9):
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(
            torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[...,
                                 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = -float('Inf')
        return logits


# ----------------------
# Training Setup
# ----------------------
def train():
    print(f"Using device: {DEVICE}")
    raw_dataset = load_dataset(
        'roneneldan/TinyStories',
        split='train',
        streaming=True
    )
    dataset = StreamingTextDataset(
        raw_dataset,
        tokenizer,
        BATCH_SIZE,
        SEQ_LEN,
        DEVICE,
        BUFFER_SIZE
    )
    dataloader = DataLoader(dataset, batch_size=None, num_workers=0)

    model = Model(
        VOCAB_SIZE,
        SEQ_LEN,
        EMBED_DIM,
        N_HEADS,
        N_LAYERS
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    writer = SummaryWriter()
    global_step = 0
    for epoch in range(NUM_EPOCHS):
        model.train()
        for step, batch in enumerate(dataloader):
            x = batch['input_ids'][:, :-1]
            y = batch['input_ids'][:, 1:]

            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            writer.add_scalar('Loss/train', loss.item(), global_step)
            perplexity = torch.exp(loss).item()
            writer.add_scalar('Perplexity/train', perplexity, global_step)
            global_step += 1

            if step % 10 == 0:
                print(
                    f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f} | Perplexity: {perplexity:.2f}")

            if step >= MAX_STEPS_PER_EPOCH:
                break

    writer.close()
    # Final sample generation
    print("\nGenerated text:")
    print(model.generate("Once upon a time", tokenizer, max_new_tokens=100))


# ----------------------
# Run Training
# ----------------------
if __name__ == "__main__":
    train()
