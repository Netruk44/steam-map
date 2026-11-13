"""Approved lower-tail rule only. Upper compression ratios never cause quarantine."""
import hashlib
from pathlib import Path
import zlib

MINIMUM_BYTES = 1024
MAXIMUM_RATIO_EXCLUSIVE = .10


def record():
    return {'version':1,'minimum_utf8_bytes':MINIMUM_BYTES,
            'compressed_ratio_strictly_below':MAXIMUM_RATIO_EXCLUSIVE,
            'compressor':'zlib','level':1,'encoding':'UTF-8','normalization':'none',
            'zlib_runtime':zlib.ZLIB_RUNTIME_VERSION,'wrapper_included':True,
            'action':'quarantine whole exact raw review version; no upper-ratio exclusion',
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def measure(text):
    data=text.encode('utf-8');size=len(data)
    if size<MINIMUM_BYTES:
        return {'utf8_bytes':size,'eligible':False,'quarantine':False}
    compressed=len(zlib.compress(data,1));ratio=compressed/size
    return {'utf8_bytes':size,'compressed_bytes':compressed,'ratio':ratio,
            'eligible':True,'quarantine':ratio<MAXIMUM_RATIO_EXCLUSIVE}
