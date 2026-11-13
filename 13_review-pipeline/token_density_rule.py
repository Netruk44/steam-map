"""Approved whole-effective-review token density rule; no model weights required."""
import hashlib
from pathlib import Path

MINIMUM_BYTES = 1024
MAXIMUM_TOKENS_PER_BYTE = .5


def record(provenance, sanitizer_sha):
    return {'version':1,'minimum_utf8_bytes':MINIMUM_BYTES,
            'tokens_per_utf8_byte_strictly_above':MAXIMUM_TOKENS_PER_BYTE,
            'input':'whole effective review after approved sanitization',
            'counting':'content only; no special tokens, heading, padding or truncation',
            'tokenizer':{k:provenance[k] for k in ['model_name','resolved_revision','tokenizer_sha256']},
            'sanitizer_policy_sha256':sanitizer_sha,
            'action':'quarantine whole exact raw review version; retain raw text and evidence',
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def measure(text, tokens):
    size=len(text.encode('utf-8'))
    if size<MINIMUM_BYTES:
        return {'utf8_bytes':size,'content_tokens':None,'eligible':False,'quarantine':False}
    if not isinstance(tokens,int) or isinstance(tokens,bool) or tokens<0:
        raise ValueError('A nonnegative integer content token count is required')
    return {'utf8_bytes':size,'content_tokens':tokens,'tokens_per_utf8_byte':tokens/size,
            'eligible':True,'quarantine':tokens/size>MAXIMUM_TOKENS_PER_BYTE}
