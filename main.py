import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, IterableDataset
from transformers import GPT2Tokenizer
from datasets import load_dataset
from tqdm import tqdm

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
            joined_text,
            add_special_tokens=False,
            return_tensors='pt'
        )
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
class RotaryPositionalEmbeddings(nn.Module):
    def __init__(self, dim, max_seq_len=2048):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len

        # Calculate inverse frequencies and register as a buffer
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute and cache the sinusoidal embeddings
        self._set_cos_sin_cache(
            seq_len=max_seq_len, device=self.inv_freq.device, dtype=torch.float32)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Emulate complex numbers to be compatible with torch.view_as_real
        emb = torch.cat((freqs, freqs), dim=-1)

        # Pre-compute cosine and sine values and cache them
        cos_cached = emb.cos()[None, :, None, :]
        sin_cached = emb.sin()[None, :, None, :]
        self.register_buffer(
            "cos_cached", cos_cached.to(dtype), persistent=False)
        self.register_buffer(
            "sin_cached", sin_cached.to(dtype), persistent=False)

    def forward(self, x, xpos=0):
        # x: [batch_size, seq_len, num_heads, head_dim]
        seq_len = x.shape[1]
        head_dim = x.shape[-1]

        # Ensure cache is large enough
        if seq_len > self.max_seq_len:
            self._set_cos_sin_cache(
                seq_len=seq_len, device=x.device, dtype=x.dtype)
            self.max_seq_len = seq_len

        # Use the cached values, sliced to head_dim//2 for complex multiplication
        cos = self.cos_cached[:, xpos:xpos+seq_len, ..., :head_dim//2]
        sin = self.sin_cached[:, xpos:xpos+seq_len, ..., :head_dim//2]

        # Apply the rotation using complex number logic
        x_complex = torch.view_as_complex(
            x.float().reshape(*x.shape[:-1], -1, 2))
        cos_sin = torch.view_as_complex(torch.stack((cos, sin), dim=-1))

        x_rotated = x_complex * cos_sin
        x_out = torch.view_as_real(x_rotated).flatten(3).type_as(x)

        return x_out


class MLA(nn.Module):
    def __init__(self, dim_embed, nhead, dim_compress):
        super().__init__()
        self.nhead = nhead
        self.dim_head = dim_embed // nhead
        self.dim_compress = dim_compress

        # Layer norms
        self.norm1 = nn.RMSNorm(dim_compress)
        self.norm2 = nn.RMSNorm(dim_compress)
        self.norm3 = nn.RMSNorm(dim_embed)

        # Linear projections
        self.w_d_kv = nn.Linear(dim_embed, dim_compress, bias=False)
        self.w_u_k = nn.Linear(dim_compress, dim_embed, bias=False)
        self.w_u_v = nn.Linear(dim_compress, dim_embed, bias=False)

        self.w_d_q = nn.Linear(dim_embed, dim_compress, bias=False)
        self.w_u_q = nn.Linear(dim_compress, dim_embed, bias=False)

        # RoPE projections
        self.w_kr = nn.Linear(dim_embed, dim_embed, bias=False)
        self.w_qr = nn.Linear(dim_compress, dim_embed, bias=False)

        # Initialize RoPE
        self.rope = RotaryPositionalEmbeddings(self.dim_head)
        self.w_o = nn.Linear(dim_embed, dim_embed, bias=False)

        # Initialize absorbed weights as None
        self.absorbed_w_q = None
        self.absorbed_w_o = None

    def compute_absorbed_weights(self):
        """Compute and store the absorbed weights for inference."""
        self.absorbed_w_q = F.linear(self.w_d_q.weight.T, self.w_u_q.weight)
        self.absorbed_w_q = F.linear(self.absorbed_w_q, self.w_u_k.weight.T)
        self.absorbed_w_o = F.linear(self.w_u_v.weight.T, self.w_o.weight)

    def forward(self, h, kv_cache=None, kr_cache=None, attn_mask=None):
        B, S, _ = h.shape

        # Project input to query and key-value spaces
        cq = self.w_d_q(h)
        ckv = self.w_d_kv(h)

        # Layer Norm
        cq = self.norm1(cq)
        ckv = self.norm2(ckv)

        # Prepare RoPE inputs
        qr = self.w_qr(cq)
        kr = self.w_kr(h)

        # Reshape for RoPE application to match expected format [b, s, n_h, h_d]
        qr = qr.view(B, S, self.nhead, self.dim_head)
        kr = kr.view(B, S, self.nhead, self.dim_head)

        # Apply RoPE - input and output shapes are the same [b, s, n_h, h_d]
        qr = self.rope(qr).view(B, S, -1)
        kr = self.rope(kr).view(B, S, -1)

        if self.training:
            # Project to attention space
            qc = self.w_u_q(cq)
            kc = self.w_u_k(ckv)
            v = self.w_u_v(ckv)

            # Combine with RoPE
            q = torch.cat([qc, qr], dim=-1)
            k = torch.cat([kc, kr], dim=-1)

            # Compute attention
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            u = self.w_o(o)

        else:
            # Use pre-computed absorbed weights if available, otherwise compute them
            if self.absorbed_w_q is None or self.absorbed_w_o is None:
                self.compute_absorbed_weights()

            absorbed_q = F.linear(h, self.absorbed_w_q.T)

            if kv_cache is not None:
                ckv = torch.cat([kv_cache, ckv], dim=1)

            if kr_cache is not None:
                kr = torch.cat([kr_cache, kr], dim=1)

            # Compute attention scores
            attn_scores = torch.matmul(absorbed_q, ckv.transpose(-2, -1))
            attn_scores_rope = torch.matmul(qr, kr.transpose(-2, -1))

            # Combine scores and compute attention weights
            attn_weights = torch.softmax(
                (attn_scores + attn_scores_rope)/((self.nhead + self.dim_head) ** 0.5), dim=-1)

            # Compute output
            o = torch.matmul(attn_weights, ckv)
            u = F.linear(o, self.absorbed_w_o.T)

        # Post-attention norm
        u = self.norm3(u)
        return u, ckv, kr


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
        self.attn = MLA(embed_dim, n_heads, embed_dim // 4)

        self.norm2 = nn.RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, 4 * embed_dim, dropout)

    def forward(self, x, attn_mask=None):
        x_norm1 = self.norm1(x)
        attn_out, _, _ = self.attn(x_norm1, attn_mask=attn_mask)
        x = x + attn_out

        x_norm2 = self.norm2(x)
        x = x + self.mlp(x_norm2)
        return x


class Model(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_heads, n_layers):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([
            Transformer(embed_dim, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.head.weight = self.token_embed.weight  # weight tying
        self.attn_mask_cache = {}  # Cache for square masks

    def _get_mask(self, T, device):
        if T not in self.attn_mask_cache:
            mask = torch.nn.Transformer.generate_square_subsequent_mask(T)
            self.attn_mask_cache[T] = mask
        return self.attn_mask_cache[T].to(device)

    def forward(self, idx):
        T = idx.size(1)
        x = self.token_embed(idx)
        attn_mask = self._get_mask(T, x.device)

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, prompt, tokenizer, max_new_tokens=100, seq_len=SEQ_LEN):
        self.eval()
        context = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        for _ in range(max_new_tokens):
            input = context[:, -seq_len:]
            logits = self.forward(input)
            logits = logits[:, -1, :]
            logits = self.top_k_logits(logits)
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
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    VOCAB_SIZE = tokenizer.vocab_size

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
        EMBED_DIM,
        N_HEADS,
        N_LAYERS
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    writer = SummaryWriter()
    global_step = 0
    for epoch in range(NUM_EPOCHS):
        model.train()
        dataloader_tqdm = tqdm(enumerate(dataloader),
                               total=MAX_STEPS_PER_EPOCH, desc=f"Epoch {epoch}")
        for step, batch in dataloader_tqdm:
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
            dataloader_tqdm.set_postfix(
                {"loss": loss.item(), "perplexity": perplexity})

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
