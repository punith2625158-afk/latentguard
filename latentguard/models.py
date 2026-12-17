"""Small real transformer for offline experiments, optional HF backend."""
import torch
from torch import nn
import numpy as np

VOCAB = '0123456789+*='

class TinyTransformer(nn.Module):
    def __init__(self, width=48, layers=3):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), width)
        self.pos = nn.Parameter(torch.randn(6, width)*.02)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., batch_first=True, norm_first=True) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 10)

    def forward(self, ids, steer=None):
        x = self.embed(ids) + self.pos[:ids.shape[1]]
        states = []
        mask = torch.ones(ids.shape[1],ids.shape[1],dtype=torch.bool,device=ids.device).triu(1)
        for i, block in enumerate(self.blocks):
            x = block(x, src_mask=mask)
            if steer is not None and i == steer[0]:
                # Only the final-token residual stream is intervened on.
                x = x.clone(); x[:, -1] += steer[1].to(x)
            states.append(x[:, -1])
        return self.head(self.norm(x[:, -1])), torch.stack(states, dim=1)


def encode(prompts):
    return torch.tensor([[VOCAB.index(c) for c in p] for p in prompts],dtype=torch.long)


def train_tiny(tasks, seed=42, epochs=24):
    torch.manual_seed(seed)
    model = TinyTransformer()
    train = [t for t in tasks if t.split == 'model_train']
    # Both orderings are trained, but entire unordered pairs are held out.
    x = encode([p for t in train for p in (t.prompt,t.retry_prompt)])
    y = torch.tensor([t.answer for t in train for _ in range(2)])
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train(); total = 0.
        for idx in torch.randperm(len(y),generator=rng).split(128):
            opt.zero_grad(); logits,_ = model(x[idx]); loss = nn.functional.cross_entropy(logits,y[idx]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total += loss.item()*len(idx)
        losses.append(total/len(y))
    return model.eval(), losses


class TinyBackend:
    def __init__(self, model): self.model = model.eval()
    @torch.inference_mode()
    def extract(self, prompts, steer=None):
        pairs = [self.model(x,steer) for x in encode(prompts).split(128)]
        return tuple(torch.cat([p[i] for p in pairs]).cpu().numpy() for i in range(2))


class HFBackend:
    """Restricted 10-way next-token task; not free-form hallucination detection.

    Each digit must tokenize as a single distinct continuation for every prompt.
    Only decoder-only models exposing hidden_states are supported.
    """
    def __init__(self, model_id, revision, device='cpu'):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=False, use_safetensors=True, attn_implementation='eager').to(device).eval()
        if self.model.config.is_encoder_decoder: raise ValueError('decoder-only model required')
        self.device = device

    @torch.inference_mode()
    def extract(self, prompts):
        logits, states = [], []
        for prompt in prompts:
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not ids: raise ValueError('empty tokenized prompt')
            choices = []
            for i in range(10):
                full = self.tokenizer.encode(prompt+str(i), add_special_tokens=False)
                if full[:-1] != ids: raise ValueError('prompt/digit token boundary is not stable; change prompt format')
                choices.append(full[-1])
            if len(set(choices)) != 10: raise ValueError('digit labels not distinct')
            out = self.model(input_ids=torch.tensor([ids],device=self.device), output_hidden_states=True, use_cache=False)
            logits.append(out.logits[0,-1,choices].float().cpu().numpy())
            states.append(torch.stack([h[0,-1].float().cpu() for h in out.hidden_states[1:]]).numpy())
        return np.stack(logits), np.stack(states)
