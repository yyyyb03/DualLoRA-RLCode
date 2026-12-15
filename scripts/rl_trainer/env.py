import torch
from typing import List, Tuple, Callable, Optional
from torch.distributions import Categorical
import sys
import copy
from GPTModel.load_data import AminoAcidTokenizer

class LlmProteinEnv(object):
    def __init__(
            self, 
            tokenizer: AminoAcidTokenizer,
            max_seq_len: int, 
            reward_fn: Callable[[List[str]], float]):
        
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.reward_fn = reward_fn
        self.eos_id = tokenizer.eos_id 
        
        self.batch_size = 0
        self.device = None
        self.is_done: torch.Tensor = None

    def reset(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        self.device = prompt_ids.device
        self.batch_size = prompt_ids.size(0)
        # current_ids: (B, L)
        self.current_ids: torch.Tensor = prompt_ids.clone()
        
        # is_done: (B,)
        self.is_done: torch.Tensor = torch.zeros(
            (self.batch_size, ), dtype=torch.bool, device=self.device)
        
        return self._encode_state()

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, bool, dict]:
        """
            执行一步动作。
            Args:
                action: 动作ID张量, 形状必须为 (B,)
            Returns:
                next_state, instant_reward (B,), done_mask (标量), info
        """
        
        instant_reward = torch.zeros_like(action, dtype=torch.float)
        info: dict = {'final_reward': torch.zeros_like(action, dtype=torch.float)}
        
        if self.is_done.all():
            return self._encode_state(), instant_reward, True, info
        
        self.current_ids = torch.cat([self.current_ids, action.unsqueeze(dim=1)], dim=1)
        is_eos = (action == self.eos_id)
        is_max_len = (self.current_ids.size(1) >= self.max_seq_len)
        self.is_done = self.is_done | is_eos | is_max_len
        done_scalar: bool = self.is_done.all().item()
        
        if done_scalar:
            ids: torch.Tensor = self.current_ids.tolist()
            seqs: list[str] = self.tokenizer.batch_decode(sequences_ids=ids, skip_special_tokens=True)
            final_rewards: List[float] = self.reward_fn(seqs)
            if isinstance(final_rewards, list):
                instant_reward = torch.tensor(final_rewards, dtype=torch.float, device=self.device)
                info['final_reward'] = instant_reward.clone()
            if isinstance(final_rewards, dict):
                instant_reward = final_rewards
                info['final_reward'] = copy.deepcopy(instant_reward)
            
            info['final_sequence'] = seqs
        
        # next_state
        next_state = self._encode_state()

        return next_state, instant_reward, done_scalar, info

    def _encode_state(self) -> torch.Tensor:
        return self.current_ids