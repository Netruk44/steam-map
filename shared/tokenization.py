"""Token counting shared by input preparation and page packing."""
import copy
import threading

class TokenCounts:
    def __init__(self, model, batch_size):
        self.model, self.batch_size = model, batch_size

    def clone(self):
        # No weights are loaded by pack.py. Each worker needs only a private
        # tokenizer; do not share its mutable padding/truncation state or lock.
        model = copy.copy(self.model)
        if hasattr(model, 'tokenizer'):
            model.tokenizer = copy.deepcopy(model.tokenizer)
            model._tokenizer_lock = threading.Lock()
        return TokenCounts(model, self.batch_size)

    def counts(self, texts, content):
        result = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            if self.batch_size == 1 or not hasattr(self.model, 'tokenizer'):
                count = (lambda s: len(self.model.tokenize_content(s))) if content else self.model.count_document_tokens
                result.extend(count(s) for s in chunk)
            else:
                with self.model._tokenizer_lock:
                    encoded = self.model.tokenizer(chunk, add_special_tokens=not content,
                        truncation=False, padding=False, return_attention_mask=False,
                        return_token_type_ids=False)['input_ids']
                if len(encoded) != len(chunk):
                    raise ValueError('Tokenizer changed batch membership')
                result.extend(len(ids) for ids in encoded)
        return result

