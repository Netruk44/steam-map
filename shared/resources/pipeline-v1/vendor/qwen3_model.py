import gc
import logging
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import List, Optional

import threading
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoConfig, AutoModel, AutoTokenizer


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
            max_length: Optional[int] = None,
            revision: Optional[str] = None,
            load_weights: bool = True,
            local_files_only: bool = False,
            mps_pad_multiple: int = 128,
            memory_log_every: int = 0):
        if mps_pad_multiple < 0 or memory_log_every < 0:
            raise ValueError('MPS padding multiple and memory log interval must be nonnegative')
        self.mps_pad_multiple = mps_pad_multiple
        self.memory_log_every = memory_log_every
        self._embedding_calls = 0
        self.model_name = model_name if model_name is not None else 'Qwen/Qwen3-Embedding-0.6B'
        logging.debug(f'Loading Qwen3 model {self.model_name}')

        # Qwen3 expects left padding for embeddings.
        self.config = AutoConfig.from_pretrained(self.model_name, revision=revision, local_files_only=local_files_only)
        self.resolved_revision = getattr(self.config, '_commit_hash', None) or revision
        self._config_sha256 = hashlib.sha256(json.dumps(self.config.to_dict(),sort_keys=True).encode()).hexdigest()
        self.max_length = max_length if max_length is not None else getattr(self.config, 'max_position_embeddings', 8192)
        if self.max_length <= 0 or self.max_length > getattr(self.config, 'max_position_embeddings', self.max_length):
            raise ValueError('Configured context exceeds the model context or is not positive')
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.resolved_revision,
            padding_side='left', local_files_only=local_files_only)
        # Tokenizers are not thread-safe; guard encode/decode.
        self._tokenizer_lock = threading.Lock()
        self.model = None
        if load_weights:
            self.model = AutoModel.from_pretrained(self.model_name, revision=self.resolved_revision,
                config=self.config, device_map='auto', local_files_only=local_files_only)
            self.model.eval()

        default_embedding_instruction = ''
        self.embedding_instruction = embedding_instruction if embedding_instruction is not None else default_embedding_instruction

        default_retrieval_instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        self.retrieval_instruction = retrieval_instruction if retrieval_instruction is not None else default_retrieval_instruction

        # Include the complete tokenizer rules, not only its model identifier.
        tokenizer_state = {'backend': self.tokenizer.backend_tokenizer.to_str(),
            'special_tokens': self.tokenizer.special_tokens_map, 'padding_side': self.tokenizer.padding_side}
        self._tokenizer_sha256 = hashlib.sha256(json.dumps(tokenizer_state,sort_keys=True).encode()).hexdigest()

    def _embed_texts(self, texts: List[str], strict: bool = False) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError('Preparation-only model has no embedding weights loaded')
        if not texts:
            raise ValueError('Embedding requires at least one input')
        model_device = getattr(self.model, 'device', 'cpu')
        is_mps = getattr(model_device, 'type', str(model_device)) == 'mps'
        multiple = getattr(self, 'mps_pad_multiple', 128) if is_mps else 0
        log_every = getattr(self, 'memory_log_every', 0)
        # Tokenizer is not thread-safe; guard the call.
        with self._tokenizer_lock:
            sizes = ([len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts]
                     if strict or multiple or log_every else None)
            if strict and max(sizes) > self.max_length:
                raise ValueError('Document exceeds configured context; refusing to truncate recorded input')
            actual_length = min(max(sizes), self.max_length) if sizes else None
            padded_length = min(self.max_length, ((actual_length + multiple - 1) // multiple) * multiple) if multiple else actual_length
            # Bound the number of MPSGraph shapes. Padding is masked and stays
            # inside the context; it is not added to the saved source document.
            padding = ({'padding':'max_length', 'max_length':padded_length} if multiple else
                       {'padding':True, **({'max_length':self.max_length} if not strict else {})})
            original_padding_side = getattr(self.tokenizer, 'padding_side', 'left')
            try:
                # Fully masked leading rows can produce NaNs in older MPS
                # SDPA kernels. Right padding avoids those rows and pooling
                # below explicitly selects each input's final real token.
                if multiple:
                    self.tokenizer.padding_side = 'right'
                batch_dict = self.tokenizer(
                    texts,
                    truncation=not strict,
                    **padding,
                    return_tensors="pt",
                )
            finally:
                self.tokenizer.padding_side = original_padding_side
        try:
            batch_dict = batch_dict.to(self.model.device)
            result = self._forward_embeddings(batch_dict)
        finally:
            # Drop input tensors after the forward helper has released hidden
            # states/KV outputs, before attempting to release allocator caches.
            batch_dict = None
            if is_mps:
                self.clear_cache()
        self._embedding_calls = getattr(self, '_embedding_calls', 0) + len(texts)
        if log_every and (self._embedding_calls == len(texts) or self._embedding_calls % log_every == 0):
            logging.info('Embedding memory: %s', json.dumps({
                'inputs_completed':self._embedding_calls, 'actual_tokens':actual_length,
                'padded_tokens':padded_length, **self.memory_stats()}, sort_keys=True))
        return result

    def _forward_embeddings(self, batch_dict):
        # Embeddings do not reuse past attention keys/values. Keeping pooling
        # in this scope also releases the full hidden-state output on return.
        with torch.inference_mode():
            outputs = self.model(**batch_dict, use_cache=False, return_dict=True)
            embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings.detach().cpu()

    def memory_stats(self):
        device = getattr(self.model.device, 'type', str(self.model.device))
        stats = {'device':device}
        if device == 'mps':
            stats.update({'live_tensor_bytes':torch.mps.current_allocated_memory(),
                          'driver_allocated_bytes':torch.mps.driver_allocated_memory()})
        return stats

    def _format_instruction_and_query(self, instruction: str, query: str) -> str:
        return f'Instruct: {instruction}\nQuery:{query}'

    def _format_query(self, query: str) -> str:
        return self._format_instruction_and_query(self.retrieval_instruction, query)

    def generate_embedding_for_document(self, chunk: str, verbose: bool = False) -> List[float]:
        # No instruction is required for document embeddings.
        return self._embed_texts([chunk], strict=True)[0].tolist()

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

    def tokenize_content(self, text: str) -> List[int]:
        with self._tokenizer_lock:
            return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def count_document_tokens(self, text: str) -> int:
        with self._tokenizer_lock:
            return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def get_provenance(self) -> dict:
        return {'family': 'qwen3', 'model_name': self.model_name,
            'resolved_revision': self.resolved_revision,
            'model_config_sha256': self._config_sha256,
            'tokenizer_name': self.tokenizer.name_or_path, 'tokenizer_sha256': self._tokenizer_sha256,
            'max_length': self.max_length, 'pooling': 'last non-padding token; L2 normalized',
            'document_instruction': None, 'document_special_tokens': True,
            'inference_policy':{'use_cache':False,'mps_padding_multiple':self.mps_pad_multiple,
                'mps_padding':'Masked right padding; last real token pooled; capped at configured context',
                'mps_allocator_cleanup':'Synchronize and release after every forward'},
            'transformers_version': importlib.metadata.version('transformers'),
            'torch_version': torch.__version__,
            'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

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
            torch.mps.synchronize()
            torch.mps.empty_cache()
