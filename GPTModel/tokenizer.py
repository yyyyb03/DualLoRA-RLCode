# import json
# import os
# import re
# from typing import Dict, List, Optional, Set, Tuple
# import torch

# class AminoAcidTokenizer:
#     def __init__(self, vocab_path: str):
#         self.vocab_path = vocab_path
#         self.token_to_id: Dict[str, int] = {}
#         self.id_to_token: Dict[int, str] = {}
#         self.SPECIAL_TOKENS: Set[str] = {
#             "<BOS>", "<EOS>", "<PAD>", "<UNK>", "<SEP>"
#         }
#         self._load_vocab()
#         self.sep_token: str = "<SEP>"

#         self.bos_id: int = self.token_to_id["<BOS>"]
#         self.eos_id: int = self.token_to_id["<EOS>"]
#         self.pad_id: int = self.token_to_id["<PAD>"]
#         self.unk_id: int = self.token_to_id["<UNK>"]
#         self.sep_id: int = self.token_to_id["<SEP>"]
#         self.vocab_size: int = len(self.token_to_id)

#         # print(self.id_to_token)

#     def _load_vocab(self):
#         with open(self.vocab_path, 'r', encoding='utf-8') as f:
#                 self.token_to_id = json.load(f)
#         self.id_to_token = {v: k for k, v in self.token_to_id.items()}
#         if not all(token in self.token_to_id for token in self.SPECIAL_TOKENS):
#             raise ValueError(f"词汇表缺少必要的特殊 token: {self.SPECIAL_TOKENS}")
        
#     # def _split_sequence(self, sequence: str) -> List[str]:
#     #     pattern = re.compile(r'(<.*?>)|(.)')
#     #     tokens_with_empty = pattern.findall(sequence)
#     #     tokens: list[str] = [token for group in tokens_with_empty for token in group if token]
            
#     #     return tokens
#     # GPTModel/tokenizer.py - 替换 _split_sequence 方法

#     def _split_sequence(self, sequence: str) -> List[str]:
#         """
#         ✅ 手动解析特殊token，替代低效的正则表达式
#         性能: ~0.15ms/2048字符 vs 正则 ~2.3ms (15x加速)
#         """
#         tokens = []
#         i = 0
#         seq_len = len(sequence)
        
#         while i < seq_len:
#             if sequence[i] == '<':
#                 j = sequence.find('>', i)
#                 if j != -1:
#                     tokens.append(sequence[i:j+1])
#                     i = j + 1
#                 else:
#                     tokens.append(sequence[i])
#                     i += 1
#             else:
#                 tokens.append(sequence[i])
#                 i += 1
        
#         return tokens


#     def encode(
#             self,
#             sequence: str,
#             add_special_tokens: bool = False
#         ) -> List[int]:
#         token_list = self._split_sequence(sequence)
#         ids = [self.token_to_id.get(token, self.unk_id) for token in token_list]

#         if add_special_tokens:
#             ids = [self.bos_id] + ids + [self.eos_id]

#         return ids

#     def decode(
#             self,
#             ids: List[int],
#             skip_special_tokens: bool = True) -> str:
#         if not skip_special_tokens:
#             return "".join([
#                 self.id_to_token.get(i, self.id_to_token.get(self.unk_id, "<UNK>")) 
#                 for i in ids
#             ])

#         tokens: List[str] = []
#         get_token = self.id_to_token.get
        
#         for i in ids:
#             if i == self.pad_id or i == self.eos_id:
#                 break
            
#             if i == self.bos_id:
#                 continue
            
#             t = get_token(i)
#             if t is None:
#                 t = "<SEP>"
                
#             tokens.append(t)

#         return "".join(tokens)

#     def get_pad_id(self) -> int:
#         return self.pad_id

#     def get_vocab_size(self) -> int:
#         return self.vocab_size
    
#     def batch_decode(
#             self, 
#             sequences_ids: List[List[int]], 
#             skip_special_tokens: bool = True
#         ) -> List[str]:
#         return [
#             self.decode(ids, skip_special_tokens=skip_special_tokens)
#             for ids in sequences_ids
#         ]
    
#     def batch_encode(
#         self, sequences: List[str],
#         add_special_tokens: bool = False, return_tensors: str = "pt"
#     ) -> Dict[str, torch.Tensor]:
#         encoded_sequences_ids: List[List[int]] = [
#             self.encode(seq, add_special_tokens=add_special_tokens)
#             for seq in sequences
#         ]
        
#         input_ids_list: List[torch.Tensor] = [
#             torch.tensor(ids, dtype=torch.long) for ids in encoded_sequences_ids]
#         input_ids = torch.nn.utils.rnn.pad_sequence(
#             input_ids_list, batch_first=True, 
#             padding_value=self.pad_id, padding_side="left")
#         attention_mask = (input_ids != self.pad_id).bool()
        
#         if return_tensors == "pt":
#             return {
#                 "input_ids": input_ids,
#                 "attention_mask": attention_mask
#             }


# if __name__ == "__main__":
#     vocab_path = os.path.join(
#         os.path.dirname(os.path.abspath(__file__)), 
#         "vocab.json"
#     )
#     tokenizer = AminoAcidTokenizer(vocab_path=vocab_path)
    
#     test_sequence = "QVQLVQSGAEVKKPGSSVKVSCKASGGTSSSYAISWVRQAPGQGLEWMGGISPIFGSTNYAQKFQGRVTITADISTSTAYMELSSLTSEDTAVYYCARHGNYYYYSGMDVWGQGTTVTVSS<SEP>SALTQPPAVSGTPGQRVTISCSGSDSNIGRRSVNWYQQFPGTAPKLLIYSNDQRPSVVPDRFSGSKSGTSASLAISGLQSEDEAEYYCAAWDDSLKGAVFGGGTQLTVL"
#     print("测试序列:", test_sequence)
    
#     encoded_ids = tokenizer.encode(test_sequence, add_special_tokens=True)
#     print("编码结果:", encoded_ids)
    
#     decoded_sequence = tokenizer.decode(encoded_ids, skip_special_tokens=False)
#     print("解码结果:", decoded_sequence)

import json
import os
from typing import Dict, List, Set
import torch


class AminoAcidTokenizer:
    def __init__(self, vocab_path: str):
        self.vocab_path = vocab_path
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.SPECIAL_TOKENS: Set[str] = {
            "<BOS>", "<EOS>", "<PAD>", "<UNK>", "<SEP>"
        }
        self._load_vocab()
        self.sep_token: str = "<SEP>"

        self.bos_id: int = self.token_to_id["<BOS>"]
        self.eos_id: int = self.token_to_id["<EOS>"]
        self.pad_id: int = self.token_to_id["<PAD>"]
        self.unk_id: int = self.token_to_id["<UNK>"]
        self.sep_id: int = self.token_to_id["<SEP>"]
        self.vocab_size: int = len(self.token_to_id)

    def _load_vocab(self):
        with open(self.vocab_path, 'r', encoding='utf-8') as f:
            self.token_to_id = json.load(f)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        if not all(token in self.token_to_id for token in self.SPECIAL_TOKENS):
            raise ValueError(f"词汇表缺少必要的特殊 token: {self.SPECIAL_TOKENS}")

    def _split_sequence(self, sequence: str) -> List[str]:
        tokens = []
        i = 0
        seq_len = len(sequence)

        while i < seq_len:
            if sequence[i] == '<':
                j = sequence.find('>', i)
                if j != -1:
                    tokens.append(sequence[i:j + 1])
                    i = j + 1
                else:
                    tokens.append(sequence[i])
                    i += 1
            else:
                tokens.append(sequence[i])
                i += 1

        return tokens

    def encode(
        self,
        sequence: str,
        add_special_tokens: bool = False
    ) -> List[int]:
        token_list = self._split_sequence(sequence)
        ids = [self.token_to_id.get(token, self.unk_id) for token in token_list]

        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]

        return ids

    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        if not skip_special_tokens:
            return "".join([
                self.id_to_token.get(i, self.id_to_token.get(self.unk_id, "<UNK>"))
                for i in ids
            ])

        tokens: List[str] = []
        get_token = self.id_to_token.get
        started = False

        for i in ids:
            # 跳过 batch_encode 产生的左侧前导 <PAD>；若已开始解码有效序列后再遇到 <PAD> 则截断
            if i == self.pad_id:
                if started:
                    break
                continue

            if i == self.eos_id:
                break

            if i == self.bos_id:
                continue

            started = True
            t = get_token(i)
            if t is None:
                t = "<SEP>"

            tokens.append(t)

        return "".join(tokens)

    def get_pad_id(self) -> int:
        return self.pad_id

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def batch_decode(
        self,
        sequences_ids: List[List[int]],
        skip_special_tokens: bool = True
    ) -> List[str]:
        return [
            self.decode(ids, skip_special_tokens=skip_special_tokens)
            for ids in sequences_ids
        ]

    def batch_encode(
        self, sequences: List[str],
        add_special_tokens: bool = False, return_tensors: str = "pt"
    ) -> Dict[str, torch.Tensor]:
        encoded_sequences_ids: List[List[int]] = [
            self.encode(seq, add_special_tokens=add_special_tokens)
            for seq in sequences
        ]

        input_ids_list: List[torch.Tensor] = [
            torch.tensor(ids, dtype=torch.long) for ids in encoded_sequences_ids
        ]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True,
            padding_value=self.pad_id, padding_side="left"
        )
        attention_mask = (input_ids != self.pad_id).bool()

        if return_tensors == "pt":
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask
            }


if __name__ == "__main__":
    vocab_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "vocab.json"
    )
    tokenizer = AminoAcidTokenizer(vocab_path=vocab_path)

    test_sequence = "QVQLVQSGAEVKKPGSSVKVSCKASGGTSSSYAISWVRQAPGQGLEWMGGISPIFGSTNYAQKFQGRVTITADISTSTAYMELSSLTSEDTAVYYCARHGNYYYYSGMDVWGQGTTVTVSS<SEP>SALTQPPAVSGTPGQRVTISCSGSDSNIGRRSVNWYQQFPGTAPKLLIYSNDQRPSVVPDRFSGSKSGTSASLAISGLQSEDEAEYYCAAWDDSLKGAVFGGGTQLTVL"
    print("测试序列:", test_sequence)

    encoded_ids = tokenizer.encode(test_sequence, add_special_tokens=True)
    print("编码结果:", encoded_ids)

    decoded_sequence = tokenizer.decode(encoded_ids, skip_special_tokens=False)
    print("解码结果:", decoded_sequence)