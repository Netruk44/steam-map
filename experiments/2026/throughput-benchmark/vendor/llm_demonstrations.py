"""Build auditable, source-preserving few-shot chat demonstrations for both output protocols."""
import hashlib
import json
from pathlib import Path

from llm_constraints import candidates,ids_to_offsets,marked_source,reconstruct

ROOT=Path(__file__).resolve().parent
DEFAULT_EXAMPLES=ROOT/'examples/llm-sections-v1.json'


def load_demonstrations(path,count,policy,templates,panel):
    if type(count) is not int or count<0:raise ValueError('Shot count must be a nonnegative integer')
    if not count:return None
    path=path.resolve(strict=True);raw=path.read_bytes();record=json.loads(raw)
    if record['kind']!='synthetic_segmentation_demonstrations':raise ValueError('Unknown demonstration format')
    if count>len(record['examples']):raise ValueError('Insufficient demonstration examples')
    result={'file':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'count':count,
        'selection':'First N examples in frozen file order; shared semantic sections across both arms',
        'examples':[],'messages':{'copy':[],'ids':[]}}
    seen=set()
    for example in record['examples'][:count]:
        if example['id'] in seen:raise ValueError('Duplicate demonstration ID')
        seen.add(example['id']);sections=example['sections']
        if not isinstance(sections,list) or not sections or any(not isinstance(s,str) or not s.strip() for s in sections):
            raise ValueError('Demonstrations require nonempty source sections')
        text=''.join(sections)
        if any(text==case['text'] for case in panel['cases']):raise ValueError('Demonstration duplicates a frozen evaluation review')
        if '§' in text:raise ValueError('Demonstration source collides with separator')
        offsets=[];offset=0
        for section in sections[:-1]:offset+=len(section);offsets.append(offset)
        positions=candidates(text,policy);lookup={p['offset']:p['id'] for p in positions}
        if any(offset not in lookup for offset in offsets):raise ValueError('Demonstration boundary outside declared ID candidate space')
        raw_ids=json.dumps({'boundary_ids':[lookup[offset] for offset in offsets]},separators=(',',':'))
        if ids_to_offsets(raw_ids,positions)!=offsets:raise ValueError('Demonstration ID reconstruction differs')
        if [c['text'] for c in reconstruct(text,offsets)]!=sections:raise ValueError('Demonstration source reconstruction differs')
        for method,user,assistant in (
            ('copy',templates['copy'].replace('__SOURCE__',text),'§'.join(sections)),
            ('ids',templates['ids'].replace('__MARKED_SOURCE__',marked_source(text,positions)),raw_ids)):
            result['messages'][method].extend(({'role':'user','content':user},{'role':'assistant','content':assistant}))
        result['examples'].append({**example,'text':text,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'boundary_offsets':offsets,'candidate_positions':positions,'raw_ids':raw_ids})
    return result


def messages(system,user,demonstrations=None,method=None):
    return [{'role':'system','content':system}]+(demonstrations['messages'][method] if demonstrations else [])+[{'role':'user','content':user}]


def validate_tokenization(demonstrations,tokenizer,decode,safe_offsets):
    """Require that the shown copy answers can actually be emitted by the source-token mask."""
    if not demonstrations:return
    separator=tokenizer.encode('§',add_special_tokens=False)
    if len(separator)!=1:raise ValueError('Demonstration separator must be atomic')
    for example in demonstrations['examples']:
        source=tokenizer.encode(example['text'],add_special_tokens=False)
        safe=safe_offsets(example['text'],source,decode)
        inverse={offset:index for index,offset in safe.items()}
        if any(offset not in inverse for offset in example['boundary_offsets']):
            raise ValueError('Demonstration boundary is not a source-token boundary')
        generated=[];cuts=set(example['boundary_offsets'])
        for index,token in enumerate(source):
            if safe.get(index) in cuts:generated.append(separator[0])
            generated.append(token)
        if decode(generated)!='§'.join(example['sections']):raise ValueError('Demonstration token replay changed source')
