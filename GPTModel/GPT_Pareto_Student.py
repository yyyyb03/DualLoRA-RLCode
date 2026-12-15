# import math
# from typing import Dict, List, Optional, Tuple
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from GPTModel.GPT_yyb import GPTConfig, Block, GPTModel


# class AdaLNModulator(nn.Module):
#     """
#     将 K 维偏好权重向量 w 映射为每一层的 (gamma1, beta1, alpha1, gamma2, beta2, alpha2)。
#     采用 AdaLN-Zero 零初始化，使得训练第 0 步前向输出与原始 SFT GPT 100% 恒等。
#     """
#     def __init__(self, num_objectives: int, n_embd: int, cond_hidden: int = 128):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(num_objectives, cond_hidden),
#             nn.SiLU(),
#             nn.Linear(cond_hidden, n_embd * 6),
#         )
#         nn.init.zeros_(self.net[-1].weight)
#         nn.init.zeros_(self.net[-1].bias)

#     def forward(self, preference_w: torch.Tensor):
#         params = self.net(preference_w).unsqueeze(1)  # [B, 1, 6*D]
#         return torch.chunk(params, 6, dim=-1)


# class ParetoBlock(Block):
#     def __init__(self, config: GPTConfig, num_objectives: int):
#         super().__init__(config)
#         self.ada_ln = AdaLNModulator(num_objectives, config.n_embd)

#     def forward(
#         self,
#         x: torch.Tensor,
#         preference_w: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_value: Optional[Dict[str, torch.Tensor]] = None,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
#         g1, b1, a1, g2, b2, a2 = self.ada_ln(preference_w)

#         h1 = self.ln_1(x) * (1.0 + g1) + b1
#         attn_output, next_kv = self.attn(
#             h1, attention_mask=attention_mask, past_key_value=past_key_value, use_cache=use_cache
#         )
#         # 注意：对于预训练残差流使用 (1.0 + a1)，而非 0 初始化直接乘 a1
#         x = x + (1.0 + a1) * attn_output

#         h2 = self.ln_2(x) * (1.0 + g2) + b2
#         x = x + (1.0 + a2) * self.mlp(h2)
#         return x, next_kv


# class ParetoStudentGPT(nn.Module):
#     def __init__(self, config: GPTConfig, num_objectives: int = 5):
#         super().__init__()
#         self.config = config
#         self.num_objectives = num_objectives

#         self.transformer = nn.ModuleDict(dict(
#             wte=nn.Embedding(config.vocab_size, config.n_embd),
#             h=nn.ModuleList([ParetoBlock(config, num_objectives) for _ in range(config.n_layer)]),
#             ln_f=nn.LayerNorm(config.n_embd),
#         ))
#         self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
#         self.transformer.wte.weight = self.lm_head.weight

#     def load_from_sft(self, ckpt_path: str):
#         ckpt = torch.load(ckpt_path, map_location="cpu")
#         if "model_state_dict" in ckpt:
#             ckpt = ckpt["model_state_dict"]
#         if list(ckpt.keys())[0].startswith("model."):
#             ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
#         missing, unexpected = self.load_state_dict(ckpt, strict=False)
#         non_ada_missing = [k for k in missing if "ada_ln" not in k]
#         print(f"Loaded SFT base into ParetoStudentGPT. Non-AdaLN missing: {non_ada_missing} | Unexpected: {unexpected}")

#     def forward(
#         self,
#         input_ids: torch.Tensor,
#         preference_w: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
#         B, T = input_ids.size()
#         if past_key_values is not None:
#             assert T == 1

#         if preference_w.dim() == 1:
#             preference_w = preference_w.unsqueeze(0).expand(B, -1)
#         elif preference_w.size(0) == 1 and B > 1:
#             preference_w = preference_w.expand(B, -1)

#         x = self.transformer.wte(input_ids)
#         preference_w = preference_w.to(device=x.device, dtype=x.dtype)

#         next_key_values = []
#         for i, block in enumerate(self.transformer.h):
#             pkv = past_key_values[i] if past_key_values is not None else None
#             x, next_kv = block(
#                 x, preference_w=preference_w, attention_mask=attention_mask, past_key_value=pkv, use_cache=use_cache
#             )
#             if use_cache:
#                 next_key_values.append(next_kv)

#         x = self.transformer.ln_f(x)
#         logits = self.lm_head(x)
#         return logits, (next_key_values if use_cache else None)

#     def _sample_next_token(self, logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
#         logits = logits.float()
#         if temperature == 0.0:
#             return torch.argmax(logits, dim=-1, keepdim=True)
#         logits = logits / temperature
#         if top_k is not None and top_k > 0:
#             v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
#             logits[logits < v[:, [-1]]] = float('-inf')
#         return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

#     @torch.inference_mode()
#     def generate(
#         self,
#         input_ids: torch.Tensor,
#         preference_w: torch.Tensor,
#         max_length: int,
#         pad_token_id: int,
#         eos_token_id: int,
#         attention_mask: Optional[torch.Tensor] = None,
#         top_k: int = 50,
#         temperature: float = 1.0,
#     ) -> torch.Tensor:
#         self.eval()
#         B, T_prompt = input_ids.size()
#         output_ids = torch.full((B, max_length), pad_token_id, dtype=torch.long, device=input_ids.device)
#         output_ids[:, :T_prompt] = input_ids

#         # 若 T_prompt > 1 且无 pad，显式传 attention_mask=None 触发 FlashAttention causal 模式
#         attn_arg = None if (attention_mask is None or torch.all(attention_mask == 1)) else attention_mask
#         logits_prompt, past_key_values = self.forward(
#             input_ids, preference_w=preference_w, attention_mask=attn_arg, use_cache=True
#         )
#         next_tokens = self._sample_next_token(logits_prompt[:, -1, :], temperature, top_k)
#         unfinished = torch.ones(B, dtype=torch.bool, device=input_ids.device)
#         output_ids[:, T_prompt] = next_tokens.squeeze(-1)
#         T_current = T_prompt + 1

#         while T_current < max_length:
#             logits, past_key_values = self.forward(
#                 next_tokens, preference_w=preference_w, attention_mask=None, past_key_values=past_key_values, use_cache=True
#             )
#             next_tokens = self._sample_next_token(logits[:, -1, :], temperature, top_k)
#             is_eos = (next_tokens == eos_token_id).squeeze(-1)
#             unfinished = unfinished.logical_and(~is_eos)
#             next_tokens = next_tokens.masked_fill(~unfinished.unsqueeze(-1), pad_token_id)
#             output_ids[:, T_current] = next_tokens.squeeze(-1)
#             T_current += 1
#             if not unfinished.any():
#                 break

#         return output_ids[:, :T_current]

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from GPTModel.GPT_yyb import GPTConfig, Block


class AdaLNModulator(nn.Module):
    """
    将 K 维偏好权重向量 w 映射为每一层的 (gamma1, beta1, alpha1, gamma2, beta2, alpha2)。
    采用 AdaLN-Zero 零初始化，使得训练第 0 步前向输出与原始 SFT GPT 100% 恒等。
    """
    def __init__(self, num_objectives: int, n_embd: int, cond_hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_objectives, cond_hidden),
            nn.SiLU(),
            nn.Linear(cond_hidden, n_embd * 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, preference_w: torch.Tensor):
        params = self.net(preference_w).unsqueeze(1)  # [B, 1, 6*D]
        return torch.chunk(params, 6, dim=-1)


class ParetoBlock(Block):
    def __init__(self, config: GPTConfig, num_objectives: int):
        super().__init__(config)
        self.ada_ln = AdaLNModulator(num_objectives, config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        preference_w: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Dict[str, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        g1, b1, a1, g2, b2, a2 = self.ada_ln(preference_w)

        h1 = self.ln_1(x) * (1.0 + g1) + b1
        attn_output, next_kv = self.attn(
            h1, attention_mask=attention_mask, past_key_value=past_key_value, use_cache=use_cache
        )
        # 对预训练残差流使用 (1.0 + a1)，保持第 0 步恒等映射
        x = x + (1.0 + a1) * attn_output

        h2 = self.ln_2(x) * (1.0 + g2) + b2
        x = x + (1.0 + a2) * self.mlp(h2)
        return x, next_kv


class ParetoStudentGPT(nn.Module):
    def __init__(self, config: GPTConfig, num_objectives: int = 5):
        super().__init__()
        self.config = config
        self.num_objectives = num_objectives

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([ParetoBlock(config, num_objectives) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def load_from_sft(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        if list(ckpt.keys())[0].startswith("model."):
            ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
        missing, unexpected = self.load_state_dict(ckpt, strict=False)
        non_ada_missing = [k for k in missing if "ada_ln" not in k]
        print(f"Loaded SFT base into ParetoStudentGPT. Non-AdaLN missing: {non_ada_missing} | Unexpected: {unexpected}")

    def forward(
        self,
        input_ids: torch.Tensor,
        preference_w: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        B, T = input_ids.size()
        if past_key_values is not None:
            assert T == 1, "使用 KV Cache 进行增量解码时，输入序列长度 T 必须为 1。"

        if preference_w.dim() == 1:
            preference_w = preference_w.unsqueeze(0).expand(B, -1)
        elif preference_w.size(0) == 1 and B > 1:
            preference_w = preference_w.expand(B, -1)

        x = self.transformer.wte(input_ids)
        preference_w = preference_w.to(device=x.device, dtype=x.dtype)

        next_key_values = []
        all_hidden_states = () if output_hidden_states else None

        for i, block in enumerate(self.transformer.h):
            pkv = past_key_values[i] if past_key_values is not None else None
            x, next_kv = block(
                x,
                preference_w=preference_w,
                attention_mask=attention_mask,
                past_key_value=pkv,
                use_cache=use_cache,
            )
            if use_cache:
                next_key_values.append(next_kv)

        x = self.transformer.ln_f(x)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (x,)

        logits = self.lm_head(x)
        if output_hidden_states:
            return logits, (next_key_values if use_cache else None), all_hidden_states
        return logits, (next_key_values if use_cache else None)

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        forbidden_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        logits = logits.float()
        if forbidden_token_ids:
            logits = logits.clone()
            logits[:, forbidden_token_ids] = float('-inf')

        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        preference_w: torch.Tensor,
        max_length: int,
        pad_token_id: int,
        eos_token_id: int,
        attention_mask: Optional[torch.Tensor] = None,
        top_k: int = 50,
        temperature: float = 1.0,
        forbidden_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        self.eval()
        B, T_prompt = input_ids.size()
        if T_prompt >= max_length:
            return input_ids[:, :max_length]

        output_ids = torch.full((B, max_length), pad_token_id, dtype=torch.long, device=input_ids.device)
        output_ids[:, :T_prompt] = input_ids

        has_pad = (attention_mask is not None) and (not torch.all(attention_mask == 1))
        running_mask = attention_mask.bool() if has_pad else None

        logits_prompt, past_key_values = self.forward(
            input_ids,
            preference_w=preference_w,
            attention_mask=running_mask,
            use_cache=True,
        )
        next_tokens = self._sample_next_token(
            logits_prompt[:, -1, :], temperature, top_k, forbidden_token_ids
        )
        is_eos = (next_tokens == eos_token_id).squeeze(-1)
        unfinished = ~is_eos
        output_ids[:, T_prompt] = next_tokens.squeeze(-1)
        T_current = T_prompt + 1

        while T_current < max_length and unfinished.any():
            if running_mask is not None:
                # 持续向右侧追加当前 token 的有效掩码，确保左填充 <PAD> 在整个解码期间始终被屏蔽
                running_mask = torch.cat(
                    [running_mask, torch.ones((B, 1), dtype=torch.bool, device=input_ids.device)],
                    dim=1,
                )

            logits, past_key_values = self.forward(
                next_tokens,
                preference_w=preference_w,
                attention_mask=running_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_tokens = self._sample_next_token(
                logits[:, -1, :], temperature, top_k, forbidden_token_ids
            )
            is_eos = (next_tokens == eos_token_id).squeeze(-1)
            next_tokens = next_tokens.masked_fill(~unfinished.unsqueeze(-1), pad_token_id)
            unfinished = unfinished.logical_and(~is_eos)

            output_ids[:, T_current] = next_tokens.squeeze(-1)
            T_current += 1

        if past_key_values is not None:
            for kv in past_key_values:
                if kv is not None:
                    kv['key'] = kv['key'].detach()
                    kv['value'] = kv['value'].detach()
            del past_key_values

        return output_ids[:, :T_current]