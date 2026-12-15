# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# import random
# from typing import Dict, List, Optional, Tuple

# class GPTConfig:
#     def __init__(
#         self, vocab_size: int, n_layer: int,
#         n_head: int, n_embd: int, max_seq_len: int, dropout=0.1):
#         self.vocab_size = vocab_size
#         self.n_layer = n_layer
#         self.n_head = n_head
#         self.n_embd = n_embd
#         self.max_seq_len = max_seq_len
#         self.dropout = dropout
#         self.ffn_hidden = 4*n_embd
        
#     def to_dict(self):
#         return {
#             "vocab_size": self.vocab_size,
#             "n_layer": self.n_layer,
#             "n_head": self.n_head,
#             "n_embd": self.n_embd,
#             "max_seq_len": self.max_seq_len,
#             "dropout": self.dropout,
#             "ffn_hidden": self.ffn_hidden
#         }
    
#     @classmethod
#     def from_dict(cls, config_dict: dict):
#         init_params = config_dict.copy()
#         init_params.pop("ffn_hidden", None)
        
#         return cls(**init_params)

# def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
#     freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
#     t = torch.arange(end, device=freqs.device)
#     freqs = torch.outer(t, freqs).float()
#     freqs_cis = torch.polar(torch.ones_like(freqs), freqs).to(dtype=torch.complex64) 
#     return freqs_cis

# def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
#     B, H, T, D = xq.shape

#     xq_ = xq.float().reshape(B, H, T, D // 2, 2)
#     xk_ = xk.float().reshape(B, H, T, D // 2, 2)
#     xq_complex = torch.view_as_complex(xq_.contiguous())
#     xk_complex = torch.view_as_complex(xk_.contiguous())

#     freqs_cis_reshaped = freqs_cis[:T].view(1, 1, T, D // 2)

#     xq_out = xq_complex * freqs_cis_reshaped
#     xk_out = xk_complex * freqs_cis_reshaped

#     xq_out = torch.view_as_real(xq_out).flatten(3)
#     xk_out = torch.view_as_real(xk_out).flatten(3)

#     return xq_out.type_as(xq), xk_out.type_as(xk)


# class CausalSelfAttention(nn.Module):
#     def __init__(self, config: GPTConfig):
#         super(CausalSelfAttention, self).__init__()
#         assert config.n_embd % config.n_head == 0

#         self.n_head = config.n_head
#         self.n_embd = config.n_embd
#         self.head_size = self.n_embd // self.n_head
#         self.dropout = config.dropout
#         self.max_seq_len = config.max_seq_len

#         self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
#         self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

#         self.attn_dropout = nn.Dropout(self.dropout)
#         self.resid_dropout = nn.Dropout(self.dropout)

#         self.register_buffer(
#             "freqs_cis",
#             precompute_freqs_cis(self.head_size, self.max_seq_len)
#         )

#     def forward(
#         self,
#         x: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_value: Optional[Dict[str, torch.Tensor]] = None,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        
#         B, T_current, C = x.size()
        
#         qkv: torch.Tensor = self.c_attn(x)
#         q, k, v = qkv.split(self.n_embd, dim=2)
        
#         # (B, H, T_current, Head_size)
#         k = k.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)
#         q = q.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)
#         v = v.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)
        
#         T_past = 0
#         if past_key_value is not None:
#             k_past = past_key_value['key']
#             v_past = past_key_value['value']
#             T_past = k_past.size(2)
        
#         freqs_cis_current = self.freqs_cis[T_past: T_past+T_current]
#         q, k_current = apply_rotary_emb(q, k, freqs_cis_current)

#         if past_key_value is not None:
#             k = torch.cat([k_past, k_current], dim=2)
#             v = torch.cat([v_past, v], dim=2) 
#         else:
#             k = k_current 
        
#         # GPTModel/GPT.py - 修改 CausalSelfAttention.forward 中的 is_causal 判断

#         # 原代码:
#         # is_causal = True if T_current > 1 else False

#         # ✅ 修复：增量解码时也需要 causal mask，因为 KV cache 包含历史所有 token
#         # 正确逻辑：只要有 KV cache（即 T_past > 0），就需要 causal 约束
#         is_causal = (past_key_value is None) and (T_current > 1)
#         # 或者更明确的写法：
#         # is_causal = attention_mask is None  # 当没有显式 mask 时，使用 causal 模式

#         attn_mask_input = None
#         if attention_mask is not None:
#             T_total = k.size(2)
#             attn_mask_input = attention_mask[:, None, None, :T_total].bool()

#         dropout_p = self.dropout if self.training else 0.0

#         # FlashAttention kernel
#         y = F.scaled_dot_product_attention(
#             q, k, v,
#             attn_mask=attn_mask_input,
#             dropout_p=dropout_p,
#             is_causal=is_causal
#         )

#         y = y.transpose(1, 2).contiguous().view(B, T_current, C)
#         attn_output = self.resid_dropout(self.c_proj(y))
#         next_key_value = {'key': k, 'value': v} if use_cache else None

#         return attn_output, next_key_value

# class MLP(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.c_fc = nn.Linear(config.n_embd, config.ffn_hidden)
#         self.gelu = nn.GELU()
#         self.c_proj = nn.Linear(config.ffn_hidden, config.n_embd)
#         self.dropout = nn.Dropout(config.dropout)

#     def forward(self, x):
#         x = self.c_fc(x)
#         x = self.gelu(x)
#         x = self.c_proj(x)
#         x = self.dropout(x)
#         return x

# class Block(nn.Module):
#     def __init__(self, config: GPTConfig):
#         super().__init__()
#         self.ln_1 = nn.LayerNorm(config.n_embd)
#         self.attn = CausalSelfAttention(config)
#         self.ln_2 = nn.LayerNorm(config.n_embd)
#         self.mlp = MLP(config)

#     def forward(
#         self,
#         x: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_value: Optional[Dict[str, torch.Tensor]] = None,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:

#         # Attn(LayerNorm(x)) + x
#         attn_output, next_key_value = self.attn(
#             self.ln_1(x),
#             attention_mask=attention_mask,
#             past_key_value=past_key_value,
#             use_cache=use_cache
#         )
#         x = x + attn_output
        
#         # MLP(LayerNorm(x)) + x
#         x = x + self.mlp(self.ln_2(x))

#         return x, next_key_value


# class GPTModel(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.config = config

#         self.transformer = nn.ModuleDict(dict(
#             wte=nn.Embedding(config.vocab_size, config.n_embd),
#             h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
#             ln_f=nn.LayerNorm(config.n_embd),
#         ))

#         self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

#         self.apply(self._init_weights)
#         self.transformer.wte.weight = self.lm_head.weight

#         for pn, p in self.named_parameters():
#             if pn.endswith('c_proj.weight'):
#                 torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             nn.init.normal_(module.weight, mean=0.0, std=0.02)
#             if module.bias is not None:
#                 nn.init.zeros_(module.bias)
#         elif isinstance(module, nn.Embedding):
#             nn.init.normal_(module.weight, mean=0.0, std=0.02)
#         elif isinstance(module, nn.LayerNorm):
#             nn.init.zeros_(module.bias)
#             nn.init.ones_(module.weight)

#     def forward(
#         self,
#         input_ids: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
#         use_cache: bool = False,
#         output_hidden_states: bool = False, 
#     ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]], Optional[Tuple[torch.Tensor]]]:
        
#         B, T = input_ids.size()
        
#         if past_key_values is not None:
#             assert T == 1, "使用 KV Cache 进行增量解码时，输入序列长度 T 必须为 1。"
        
#         x = self.transformer.wte(input_ids)

#         next_key_values = []
#         all_hidden_states = () if output_hidden_states else None

#         for i, block in enumerate(self.transformer.h):
#             past_key_value = past_key_values[i] if past_key_values is not None else None
            
#             x, next_key_value = block(
#                 x,
#                 attention_mask=attention_mask,
#                 past_key_value=past_key_value,
#                 use_cache=use_cache
#             )
#             if use_cache:
#                 next_key_values.append(next_key_value)

#         x = self.transformer.ln_f(x)
#         if output_hidden_states:
#             all_hidden_states = all_hidden_states + (x,)

#         logits = self.lm_head(x)

#         if output_hidden_states:
#             return logits, (next_key_values if use_cache else None), all_hidden_states
#         else:
#             return logits, (next_key_values if use_cache else None)

#     def _sample_next_token(
#         self, logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
#         if temperature == 0.0:
#             next_token = torch.argmax(logits, dim=-1, keepdim=True)
#             return next_token
        
#         logits = logits / temperature
#         if top_k is not None and top_k > 0:
#             v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
#             logits[logits < v[:, [-1]]] = float('-inf')

#         probs = F.softmax(logits, dim=-1)
#         next_token = torch.multinomial(probs, num_samples=1)

#         return next_token
    
#     # GPTModel/GPT.py - 修改 generate 方法

#     @torch.inference_mode()
#     def generate(
#         self, input_ids: torch.Tensor,
#         attention_mask: torch.Tensor, max_length: int,
#         pad_token_id: int, eos_token_id: int,
#         top_k: int = 100, temperature: float = 1.5, #原始值top_k=50,temperature=1.0
#     ) -> torch.Tensor:
#         self.eval() 
#         B, T_prompt = input_ids.size()
        
#         # ✅ 核心优化 1：预分配整个输出张量，彻底干掉循环里的 torch.cat
#         output_ids = torch.full((B, max_length), pad_token_id, dtype=torch.long, device=input_ids.device)
#         output_ids[:, :T_prompt] = input_ids
        
#         # 初始前向传播，获取prompt的KV cache
#         logits_prompt, past_key_values = self.forward(
#             input_ids, 
#             attention_mask=attention_mask,
#             use_cache=True 
#         )
        
#         logits = logits_prompt[:, -1, :] 
#         next_tokens = self._sample_next_token(logits, temperature, top_k)
        
#         unfinished_sequences = torch.ones(B, dtype=torch.bool, device=input_ids.device)
#         output_ids[:, T_prompt] = next_tokens.squeeze(-1) # 写入第一个生成的token
#         T_current = T_prompt + 1 
        
#         while T_current < max_length:
#             logits, past_key_values = self.forward(
#                 next_tokens, 
#                 attention_mask=None,
#                 past_key_values=past_key_values,
#                 use_cache=True
#             )
            
#             logits = logits[:, -1, :]
#             next_tokens = self._sample_next_token(logits, temperature, top_k)
#             is_eos_token = (next_tokens == eos_token_id).squeeze(-1)
#             unfinished_sequences = unfinished_sequences.logical_and(~is_eos_token)
            
#             # Mask finished sequences
#             next_tokens = next_tokens.masked_fill(~unfinished_sequences.unsqueeze(-1), pad_token_id)
            
#             # ✅ 直接索引赋值，避免内存重分配
#             output_ids[:, T_current] = next_tokens.squeeze(-1)
#             T_current += 1
            
#             if not unfinished_sequences.any():
#                 break
        
#         # ✅ 截断到实际生成的最大长度
#         output_ids = output_ids[:, :T_current]
        
#         # 显式释放 KV cache，避免内存泄漏
#         if past_key_values is not None:
#             for i in range(len(past_key_values)):
#                 if past_key_values[i] is not None:
#                     past_key_values[i]['key'] = past_key_values[i]['key'].detach()
#                     past_key_values[i]['value'] = past_key_values[i]['value'].detach()
#             del past_key_values
        
#         del logits_prompt, logits, next_tokens, unfinished_sequences
#         return output_ids

# class GPTModelWithValueHead(GPTModel):
#     def __init__(self, config: GPTConfig):
#         super(GPTModelWithValueHead, self).__init__(config)

#         hidden_size = config.n_embd
#         dropout_prob = getattr(config, "dropout", 0.1)

#         self.value_head = nn.Sequential(
#             nn.LayerNorm(hidden_size),
#             nn.Linear(hidden_size, hidden_size),
#             nn.GELU(),
#             nn.Dropout(dropout_prob),

#             nn.Linear(hidden_size, hidden_size),
#             nn.GELU(),
#             nn.Dropout(dropout_prob),

#             nn.Linear(hidden_size, 1)
#         )
#         for module in self.value_head:
#             if isinstance(module, nn.Linear):
#                 nn.init.normal_(module.weight, mean=0.0, std=0.02)
#                 nn.init.zeros_(module.bias)

#     def forward(
#         self,
#         input_ids: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        
#         # Transformer 编码
#         x = self.transformer.wte(input_ids)
#         next_key_values = []
#         for i, block in enumerate(self.transformer.h):
#             past_key_value = past_key_values[i] if past_key_values is not None else None
#             x, next_key_value = block(
#                 x,
#                 attention_mask=attention_mask,
#                 past_key_value=past_key_value,
#                 use_cache=use_cache,
#             )
#             if use_cache:
#                 next_key_values.append(next_key_value)

#         # LayerNorm
#         x = self.transformer.ln_f(x)

#         # (B, T, vocab_size)
#         logits = self.lm_head(x)
#         # (B, T)
#         values = self.value_head(x).squeeze(-1)

#         return logits, values, (next_key_values if use_cache else None)
    

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Optional, Tuple


class GPTConfig:
    def __init__(
        self, vocab_size: int, n_layer: int,
        n_head: int, n_embd: int, max_seq_len: int, dropout=0.1
    ):
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.ffn_hidden = 4 * n_embd

    def to_dict(self):
        return {
            "vocab_size": self.vocab_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
            "max_seq_len": self.max_seq_len,
            "dropout": self.dropout,
            "ffn_hidden": self.ffn_hidden
        }

    @classmethod
    def from_dict(cls, config_dict: dict):
        init_params = config_dict.copy()
        init_params.pop("ffn_hidden", None)
        return cls(**init_params)


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs).to(dtype=torch.complex64)
    return freqs_cis


def precompute_cos_sin(dim: int, end: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, dtype=torch.float32)
    angles = torch.outer(t, freqs).float()
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    B, H, T, D = xq.shape
    xq_ = xq.float().reshape(B, H, T, D // 2, 2)
    xk_ = xk.float().reshape(B, H, T, D // 2, 2)

    c = cos[:T].float().view(1, 1, T, D // 2)
    s = sin[:T].float().view(1, 1, T, D // 2)

    xq_r, xq_i = xq_[..., 0], xq_[..., 1]
    xk_r, xk_i = xk_[..., 0], xk_[..., 1]

    xq_out = torch.stack([xq_r * c - xq_i * s, xq_r * s + xq_i * c], dim=-1).flatten(3)
    xk_out = torch.stack([xk_r * c - xk_i * s, xk_r * s + xk_i * c], dim=-1).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super(CausalSelfAttention, self).__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = self.n_embd // self.n_head
        self.dropout = config.dropout
        self.max_seq_len = config.max_seq_len

        self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        self.attn_dropout = nn.Dropout(self.dropout)
        self.resid_dropout = nn.Dropout(self.dropout)

        # 保留 freqs_cis 以 100% 兼容历史 checkpoint strict=True 加载，实际前向使用实数 cos/sin 防止 .to(bf16) 丢失虚部
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(self.head_size, self.max_seq_len)
        )
        cos_cached, sin_cached = precompute_cos_sin(self.head_size, self.max_seq_len)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Dict[str, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:

        B, T_current, C = x.size()

        qkv: torch.Tensor = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        k = k.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)
        q = q.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T_current, self.n_head, self.head_size).transpose(1, 2)

        T_past = 0
        if past_key_value is not None:
            k_past = past_key_value['key']
            v_past = past_key_value['value']
            T_past = k_past.size(2)

        cos_cur = self.cos_cached[T_past: T_past + T_current]
        sin_cur = self.sin_cached[T_past: T_past + T_current]
        q, k_current = apply_rotary_emb(q, k, cos_cur, sin_cur)

        if past_key_value is not None:
            k = torch.cat([k_past, k_current], dim=2)
            v = torch.cat([v_past, v], dim=2)
        else:
            k = k_current

        T_total = k.size(2)
        if attention_mask is not None:
            pad_mask = attention_mask[:, None, None, :T_total].bool()
            if past_key_value is None and T_current > 1:
                causal_mask = torch.ones((T_current, T_total), dtype=torch.bool, device=q.device).tril(diagonal=T_past)
                attn_mask_input = pad_mask & causal_mask.view(1, 1, T_current, T_total)
                no_valid_key = ~attn_mask_input.any(dim=-1, keepdim=True)
                if no_valid_key.any():
                    diag_mask = torch.eye(T_current, T_total, dtype=torch.bool, device=q.device).view(1, 1, T_current, T_total)
                    attn_mask_input = attn_mask_input | (no_valid_key & diag_mask)
            else:
                attn_mask_input = pad_mask
                no_valid_key = ~attn_mask_input.any(dim=-1, keepdim=True)
                if no_valid_key.any():
                    attn_mask_input = attn_mask_input.clone()
                    attn_mask_input[..., -1:] = attn_mask_input[..., -1:] | no_valid_key
            is_causal = False
        else:
            attn_mask_input = None
            is_causal = (past_key_value is None) and (T_current > 1)

        dropout_p = self.dropout if self.training else 0.0

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask_input,
            dropout_p=dropout_p,
            is_causal=is_causal
        )

        y = y.transpose(1, 2).contiguous().view(B, T_current, C)
        attn_output = self.resid_dropout(self.c_proj(y))
        next_key_value = {'key': k, 'value': v} if use_cache else None

        return attn_output, next_key_value


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.ffn_hidden)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(config.ffn_hidden, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Dict[str, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:

        attn_output, next_key_value = self.attn(
            self.ln_1(x),
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache
        )
        x = x + attn_output
        x = x + self.mlp(self.ln_2(x))
        return x, next_key_value


class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self.transformer.wte.weight = self.lm_head.weight

        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]], Optional[Tuple[torch.Tensor]]]:

        B, T = input_ids.size()

        if past_key_values is not None:
            assert T == 1, "使用 KV Cache 进行增量解码时，输入序列长度 T 必须为 1。"

        x = self.transformer.wte(input_ids)

        next_key_values = []
        all_hidden_states = () if output_hidden_states else None

        for i, block in enumerate(self.transformer.h):
            past_key_value = past_key_values[i] if past_key_values is not None else None

            x, next_key_value = block(
                x,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache
            )
            if use_cache:
                next_key_values.append(next_key_value)

        x = self.transformer.ln_f(x)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (x,)

        logits = self.lm_head(x)

        if output_hidden_states:
            return logits, (next_key_values if use_cache else None), all_hidden_states
        else:
            return logits, (next_key_values if use_cache else None)

    def _sample_next_token(
        self, logits: torch.Tensor, temperature: float, top_k: int,
        forbidden_token_ids: Optional[List[int]] = None
    ) -> torch.Tensor:
        if forbidden_token_ids:
            logits = logits.clone()
            logits[:, forbidden_token_ids] = float('-inf')

        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def generate(
        self, input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor], max_length: int,
        pad_token_id: int, eos_token_id: int,
        top_k: int = 100, temperature: float = 1.0,
        forbidden_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        self.eval()
        B, T_prompt = input_ids.size()

        output_ids = torch.full((B, max_length), pad_token_id, dtype=torch.long, device=input_ids.device)
        output_ids[:, :T_prompt] = input_ids

        running_mask = attention_mask.bool() if attention_mask is not None else (input_ids != pad_token_id)

        logits_prompt, past_key_values = self.forward(
            input_ids,
            attention_mask=running_mask,
            use_cache=True
        )

        logits = logits_prompt[:, -1, :]
        next_tokens = self._sample_next_token(logits, temperature, top_k, forbidden_token_ids)

        unfinished_sequences = torch.ones(B, dtype=torch.bool, device=input_ids.device)
        output_ids[:, T_prompt] = next_tokens.squeeze(-1)
        T_current = T_prompt + 1

        while T_current < max_length:
            running_mask = torch.cat([running_mask, unfinished_sequences.unsqueeze(1)], dim=1)
            logits, past_key_values = self.forward(
                next_tokens,
                attention_mask=running_mask,
                past_key_values=past_key_values,
                use_cache=True
            )

            logits = logits[:, -1, :]
            next_tokens = self._sample_next_token(logits, temperature, top_k, forbidden_token_ids)
            is_eos_token = (next_tokens == eos_token_id).squeeze(-1)
            unfinished_sequences = unfinished_sequences.logical_and(~is_eos_token)

            next_tokens = next_tokens.masked_fill(~unfinished_sequences.unsqueeze(-1), pad_token_id)
            output_ids[:, T_current] = next_tokens.squeeze(-1)
            T_current += 1

            if not unfinished_sequences.any():
                break

        output_ids = output_ids[:, :T_current]
        if past_key_values is not None:
            for i in range(len(past_key_values)):
                if past_key_values[i] is not None:
                    past_key_values[i]['key'] = past_key_values[i]['key'].detach()
                    past_key_values[i]['value'] = past_key_values[i]['value'].detach()
            del past_key_values
        del logits_prompt, logits, next_tokens, unfinished_sequences
        return output_ids


class GPTModelWithValueHead(GPTModel):
    def __init__(self, config: GPTConfig):
        super(GPTModelWithValueHead, self).__init__(config)

        hidden_size = config.n_embd
        dropout_prob = getattr(config, "dropout", 0.1)

        self.value_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, 1)
        )
        for module in self.value_head:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:

        x = self.transformer.wte(input_ids)
        next_key_values = []
        for i, block in enumerate(self.transformer.h):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            x, next_key_value = block(
                x,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            if use_cache:
                next_key_values.append(next_key_value)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        values = self.value_head(x).squeeze(-1)

        return logits, values, (next_key_values if use_cache else None)