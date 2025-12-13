import gc
import logging
from typing import List, Optional

import threading
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Pools the last token, respecting whether the tokenizer left-pads."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class Qwen3Model:
    def __init__(
            self,
            model_name: Optional[str] = None,
            embedding_instruction: Optional[str] = None,
            retrieval_instruction: Optional[str] = None,
            max_length: Optional[int] = None):
        self.model_name = model_name if model_name is not None else 'Qwen/Qwen3-Embedding-0.6B'
        logging.debug(f'Loading Qwen3 model {self.model_name}')

        # Qwen3 expects left padding for embeddings.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side='left')
        # Tokenizers are not thread-safe; guard encode/decode.
        self._tokenizer_lock = threading.Lock()
        self.model = AutoModel.from_pretrained(self.model_name, device_map='auto')
        self.model.eval()

        default_embedding_instruction = ''
        self.embedding_instruction = embedding_instruction if embedding_instruction is not None else default_embedding_instruction

        default_retrieval_instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        self.retrieval_instruction = retrieval_instruction if retrieval_instruction is not None else default_retrieval_instruction

        self.max_length = max_length if max_length is not None else getattr(self.model.config, "max_position_embeddings", 8192)

    def _embed_texts(self, texts: List[str]) -> torch.Tensor:
        # Tokenizer is not thread-safe; guard the call.
        with self._tokenizer_lock:
            batch_dict = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
        batch_dict = batch_dict.to(self.model.device)
        with torch.inference_mode():
            outputs = self.model(**batch_dict)
        embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.detach().cpu()

    def _format_instruction_and_query(self, instruction: str, query: str) -> str:
        return f'Instruct: {instruction}\nQuery:{query}'

    def _format_query(self, query: str) -> str:
        return self._format_instruction_and_query(self.retrieval_instruction, query)

    def generate_embedding_for_document(self, chunk: str, verbose: bool = False) -> List[float]:
        # No instruction is required for document embeddings.
        return self._embed_texts([chunk])[0].tolist()

    def generate_embedding_for_query(self, chunk: str, verbose: bool = False) -> List[float]:
        query_with_instruction = self._format_query(chunk)
        return self._embed_texts([query_with_instruction])[0].tolist()

    def generate_embedding_with_instruction(self, chunk: List[str], verbose: bool = False) -> List[float]:
        if len(chunk) == 0:
            return []
        if isinstance(chunk[0], (list, tuple)) and len(chunk[0]) >= 2:
            formatted_inputs = [
                self._format_instruction_and_query(item[0], item[1])
                for item in chunk
            ]
        else:
            formatted_inputs = chunk
        return self._embed_texts(formatted_inputs)[0].tolist()

    def get_max_document_chunk_length(self) -> int:
        return self.max_length

    def get_max_query_chunk_length(self) -> int:
        instruction_tokens = len(self.tokenize(self._format_query('')))
        return self.max_length - instruction_tokens

    def tokenize(self, text: str) -> List[int]:
        # Thread-safe wrapper around tokenizer.encode
        with self._tokenizer_lock:
            return self.tokenizer.encode(text)

    def detokenize(self, tokens: List[int]) -> str:
        # Thread-safe wrapper around tokenizer.decode
        with self._tokenizer_lock:
            return self.tokenizer.decode(tokens)

    @staticmethod
    def get_model_type() -> str:
        return 'qwen3'

    def get_model_name(self) -> str:
        return self.model_name

    @staticmethod
    def clear_cache():
        """
        Release cached Torch memory. Necessary for long-running MPS/CUDA runs where
        the allocator otherwise holds onto pages until process exit.
        """
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
