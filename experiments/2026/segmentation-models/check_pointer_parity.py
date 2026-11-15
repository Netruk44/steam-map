#!/usr/bin/env python3
"""Compare inference ports against published Python classes under the compatibility runtime."""
import argparse
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'.hf-cache'))
os.environ.setdefault('TRANSFORMERS_CACHE',str(ROOT/'.hf-cache/transformers'))
os.environ.setdefault('HF_HUB_OFFLINE','1')


if __name__=='__main__':
    import numpy as np
    import torch
    from convert_legacy import convert
    from pointer_models import SegBot, BartEDU
    from run_samples import publisher_spacing
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('model',choices=('segbot','bart-edu'));args=parser.parse_args()
    torch.set_num_threads(4);torch.manual_seed(0)
    reference=convert(args.model, write=False);reference.eval()
    configuration=json.loads((ROOT/'checkpoints'/f'{args.model}-config.json').read_text())
    model=(SegBot if args.model=='segbot' else BartEDU)(configuration)
    model.load_state_dict(reference.state_dict(),strict=True);model.eval()
    if args.model=='segbot':
        import nltk
        nltk.data.path.insert(0,str(ROOT/'.nltk-data'))
        vocabulary=json.loads((ROOT/'checkpoints/segbot-vocabulary.json').read_text());reference.use_cuda=False
    else:
        from transformers import AutoTokenizer, BartTokenizer
        tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/bart-base',local_files_only=True)
        slow=BartTokenizer.from_pretrained(ROOT/'checkpoints/bart-base',local_files_only=True)
    records=[]
    for case in json.loads((ROOT/'samples.json').read_text())['cases']:
        capture=[]
        hook=reference.nnV.register_forward_hook(lambda module,inputs,output:capture.append(torch.nn.functional.selu(output.detach()).flatten().clone()))
        with torch.inference_mode():
            if args.model=='segbot':
                words=nltk.word_tokenize(re.sub(r'\d*[\d,]*\d+','RE_DIGITS',case['text']))
                ids=[vocabulary.get(word,vocabulary['UNKNOWN']) for word in words]
                inputs=torch.tensor([ids]);real=len(ids)
                predicted,trace=model.boundaries(inputs)
                outputs=reference.predict(inputs,np.asarray([[real-1]]),torch.tensor([real]))
            else:
                prepared,_=publisher_spacing(case['text']);ids=tokenizer.encode(prepared,add_special_tokens=False)
                assert ids==slow.encode(prepared,add_special_tokens=False)
                real=len(ids);inputs=torch.tensor([ids+[1]*(128-real)]);mask=torch.tensor([[1]*real+[0]*(128-real)])
                predicted,trace=model.boundaries(inputs,mask,real)
                outputs=reference.predict(inputs,mask,np.asarray([[real-1]]),torch.tensor([128]))
            expected=[min(int(value),real-1) for value in outputs[1][0]]
        hook.remove()
        if predicted!=expected:raise ValueError(f'{case["id"]}: boundary parity failure: {predicted} / {expected}')
        if len(capture)!=len(trace):raise ValueError('Pointer step count differs')
        difference=max(float(torch.max(torch.abs(left-right))) for left,right in zip(capture,trace))
        if difference>1e-4:raise ValueError(f'Pointer score difference {difference}')
        records.append({'id':case['id'],'boundaries_identical':True,'max_abs_pointer_score_difference':difference})
    result={'status':'passed','torch':torch.__version__,'cases':records,
        'scope':'Published Python classes running under the compatibility environment, not an original Python 3.6/Torch 0.4 execution. Strict identical checkpoint tensors; same prepared inputs.'}
    (ROOT/'outputs'/f'{args.model}-port-parity-torch{torch.__version__.split("+")[0]}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
