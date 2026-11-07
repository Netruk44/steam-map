"""Backend-independent source-preserving decoding constraints and boundary-ID validation."""
from functools import lru_cache
import hashlib
import json
import re


def reconstruct(text,offsets):
    if any(type(offset) is not int for offset in offsets):raise ValueError('Boundary offsets must be integers')
    if offsets!=sorted(set(offsets)) or any(not 0<offset<len(text) for offset in offsets):
        raise ValueError('Boundaries must be unique ascending internal source offsets')
    cuts=[0]+offsets+[len(text)]
    chunks=[{'start':a,'end':b,'text':text[a:b]} for a,b in zip(cuts,cuts[1:])]
    if ''.join(c['text'] for c in chunks)!=text:raise ValueError('Source reconstruction failure')
    return chunks


def candidates(text,policy='words'):
    """Every noninitial whitespace-delimited word start; no inferred semantic boundaries."""
    if policy not in ('words','punctuation-lines'):raise ValueError('Unknown candidate policy')
    offsets=[]
    for match in re.finditer(r'(?<!\S)\S',text):
        offset=match.start();prefix=text[:offset]
        if not offset or not prefix.strip():continue
        if policy=='punctuation-lines':
            previous=prefix.rstrip();gap=prefix[len(previous):]
            previous=previous.rstrip('\"\'”’)]}')
            if '\n' not in gap and (not previous or previous[-1] not in '.!?;:,'):continue
        offsets.append(offset)
    return [{'id':index+1,'offset':offset} for index,offset in enumerate(offsets)]


def marked_source(text,positions):
    if re.search(r'⟦B\d+⟧',text):raise ValueError('Source collides with boundary marker syntax')
    chunks=[];start=0
    for position in positions:
        offset=position['offset'];chunks.extend((text[start:offset],f'⟦B{position["id"]}⟧'));start=offset
    chunks.append(text[start:]);return ''.join(chunks)


def ids_to_offsets(raw,positions):
    parsed=json.loads(raw)
    if not isinstance(parsed,dict) or set(parsed)!={'boundary_ids'}:raise ValueError('Expected boundary_ids only')
    values=parsed['boundary_ids'];lookup={p['id']:p['offset'] for p in positions}
    if (not isinstance(values,list) or any(type(n) is not int or n not in lookup for n in values)
            or values!=sorted(set(values))):raise ValueError('Invalid, repeated or unsorted candidate IDs')
    return [lookup[n] for n in values]


class CopyConstraint:
    """Consume source IDs in order, allowing one inserted separator between source tokens."""
    def __init__(self,source,separator,boundary_offsets,source_text=None):
        self.source=list(source);self.separator=separator;self.offsets=boundary_offsets
        self.position=0;self.after_separator=False;self.actions=[];self.boundaries=[]
        self.source_text=source_text

    @property
    def complete(self):return self.position==len(self.source)

    def allowed(self):
        if self.complete:return ()
        next_token=self.source[self.position];values=[next_token]
        offset=self.offsets.get(self.position)
        has_content=(self.source_text is None or offset is not None and
            bool(self.source_text[self.boundaries[-1] if self.boundaries else 0:offset].strip()) and bool(self.source_text[offset:].strip()))
        if (self.position>0 and not self.after_separator and offset is not None and next_token!=self.separator
                and (not self.boundaries or offset>self.boundaries[-1]) and has_content):
            values.append(self.separator)
        return tuple(values)

    def advance(self,token):
        if token not in self.allowed():raise ValueError('Token violates copy/insertion constraint')
        if token==self.source[self.position]:
            self.actions.append({'action':'copy','source_token_index':self.position,'token':token})
            self.position+=1;self.after_separator=False
        else:
            offset=self.offsets[self.position]
            if self.boundaries and offset<=self.boundaries[-1]:raise ValueError('Non-increasing source boundary')
            self.boundaries.append(offset);self.after_separator=True
            self.actions.append({'action':'insert_separator','source_token_index':self.position,'token':token,'offset':offset})

    def verify(self):
        if not self.complete:raise ValueError('Truncated source copy is not a successful segmentation')
        if [a['token'] for a in self.actions if a['action']=='copy']!=self.source:raise ValueError('Source token coverage differs')


class BoundaryJSON:
    """Canonical JSON language with an ascending, unique, in-range boundary-ID list."""
    prefix='{"boundary_ids":['
    def __init__(self,count):
        if type(count) is not int or count<0:raise ValueError('Invalid candidate count')
        self.count=count;self.text=''
        self.state=('fixed',0,0,'')

    @lru_cache(maxsize=16384)
    def number_prefix(self,last,digits):
        if not digits or digits[0]=='0':return False
        number=int(digits);factor=1
        while number*factor<=self.count:
            if max(number*factor,last+1)<=min((number+1)*factor-1,self.count):return True
            factor*=10
        return False

    def feed(self,state,fragment):
        phase,index,last,digits=state
        for char in fragment:
            if phase=='fixed':
                if char!=self.prefix[index]:return None
                index+=1
                if index==len(self.prefix):phase='first'
            elif phase in ('first','next'):
                if char==']' and phase=='first':phase='brace'
                elif char.isascii() and char.isdigit() and self.number_prefix(last,char):phase='number';digits=char
                else:return None
            elif phase=='number':
                if char.isascii() and char.isdigit():
                    digits+=char
                    if not self.number_prefix(last,digits):return None
                else:
                    number=int(digits)
                    if not last<number<=self.count:return None
                    if char==']':phase='brace'
                    elif char==',' and number<self.count:phase='next';last=number;digits=''
                    else:return None
            elif phase=='brace':
                if char!='}':return None
                phase='done'
            else:return None
        return phase,index,last,digits

    def accepts(self,fragment):return bool(fragment) and self.feed(self.state,fragment) is not None

    @lru_cache(maxsize=32768)
    def viable(self,text):
        return self.feed(('fixed',0,0,''),text) is not None

    @property
    def complete(self):return self.text.endswith(']}') and self.viable(self.text)

    def advance(self,fragment):
        if not self.accepts(fragment):raise ValueError('Token violates boundary-ID JSON grammar')
        self.state=self.feed(self.state,fragment)
        self.text+=fragment


def safe_token_offsets(text,ids,decode):
    if decode(ids)!=text:raise ValueError('Tokenizer cannot round-trip the complete source verbatim')
    result={}
    for index in range(1,len(ids)):
        prefix=decode(ids[:index])
        if text.startswith(prefix) and prefix+decode(ids[index:])==text and 0<len(prefix)<len(text):
            result[index]=len(prefix)
    return result
