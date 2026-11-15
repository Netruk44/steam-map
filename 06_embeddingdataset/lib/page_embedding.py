"""Execution adapter for frozen float32 page embeddings; no asset rewrites."""
from common import file_sha


def padded_length(tokens, multiple, context):
    if tokens <= 0 or tokens > context:
        raise ValueError('Page exceeds context or has no tokens; refusing truncation')
    return min(context, ((tokens+multiple-1)//multiple)*multiple) if multiple else tokens


class PageBatchEncoder:
    """Tokenize once, verify packed counts, then use the frozen forward/cleanup."""
    def __init__(self, model):
        self.model = model
        self.device = getattr(model.model.device, 'type', str(model.model.device))
        self.multiple = model.mps_pad_multiple if self.device == 'mps' else 0
        self.last_batch = None

    def prepare(self, texts, input_tokens):
        if not texts or len(texts) != len(input_tokens):
            raise ValueError('Expected matching nonempty text/token-count lists')
        width = padded_length(max(input_tokens), self.multiple, self.model.max_length)
        # Stored counts determine padding, not truncation. Fresh masks below
        # must reproduce those exact counts before any model forward is allowed.
        with self.model._tokenizer_lock:
            tokenizer = self.model.tokenizer
            original = tokenizer.padding_side
            try:
                if self.multiple:
                    tokenizer.padding_side = 'right'
                batch = tokenizer(texts, add_special_tokens=True, truncation=False,
                    padding='max_length', max_length=width, return_tensors='pt')
            finally:
                tokenizer.padding_side = original
        sizes = batch['attention_mask'].sum(dim=1).tolist()  # CPU, before device transfer.
        if sizes != list(input_tokens):
            raise ValueError('Packed page token count differs from fresh tokenization')
        if tuple(batch['input_ids'].shape) != (len(texts), width):
            raise ValueError('Unexpected padded input shape; refusing truncation')
        self.last_batch = {'inputs': len(texts), 'actual_tokens': sum(sizes),
                           'padded_length': width, 'padded_tokens': width*len(texts)}
        return batch

    def __call__(self, texts, input_tokens):
        batch = self.prepare(texts, input_tokens)
        try:
            batch = batch.to(self.model.model.device)
            # Frozen helper: inference_mode, use_cache=False, last-real-token
            # pooling, normalization, and compact CPU tensors on return.
            result = self.model._forward_embeddings(batch)
        finally:
            batch = None
            if self.device == 'mps':
                self.model.clear_cache()
        return result.numpy()  # No tensor -> Python numbers -> NumPy round trip.


def execution_record(args, multiple):
    return {'mode': 'length-grouped-page-batches', 'batch_size': args.batch_size,
        'max_batch_tokens': args.max_batch_tokens, 'lookahead': args.lookahead,
        'padding_multiple': multiple, 'dtype': 'float32',
        'tokenization': 'One tokenizer call per batch; verify exact packed token counts',
        'durability': 'One transaction per completed, fully validated batch',
        'implementation_sha256': file_sha(__file__)}
