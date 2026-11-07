"""Isolated synthetic smoke test; no synthetic data enters an actual run."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from run import prepare,analyze,save,sha,unit


class PipelineTest(unittest.TestCase):
    def test_prepare_to_profiles_without_model_weights(self):
        with tempfile.TemporaryDirectory(prefix='ordered-page-fixture-') as folder:
            base=Path(folder)/'source';output=Path(folder)/'output'
            (base/'embeddings/implementation').mkdir(parents=True);(base/'embeddings/vectors').mkdir();(base/'analysis').mkdir()
            for name in ['qwen3_model.py','embed_split_reviews.py']:(base/'embeddings/implementation'/name).write_text('# Synthetic fixture; no model weights\n')
            rng=np.random.default_rng(45);cases=[];games=[];mappings={};keys=[];vectors=[];centers=[]
            for app in range(1,13):
                ids=[];gv=[]
                for ri in range(2):
                    cid=f'{app}-{ri+1}';ids.append(cid);text=f'Synthetic {cid} first. Synthetic {cid} second.'
                    cases.append({'id':cid,'appid':app,'review_id':ri+1,'text':text});mid=text.index(' Synthetic')
                    rows=[]
                    for si,(start,end) in enumerate([(0,mid),(mid,len(text))]):
                        part=text[start:end];key=hashlib.sha256(('Review:'+part).encode()).hexdigest();v=unit(rng.normal(size=8));keys.append(key);vectors.append(v);gv.append(v)
                        rows.append({'document_id':key,'section_index':si,'start':start,'end':end,'text':part,'content_tokens':100})
                    mappings[cid]=rows
                games.append({'appid':app,'title':f'Synthetic game {app}','anchor':True,'ordered_case_ids':ids});centers.append(unit(np.mean(gv,axis=0)))
            np.savez(base/'embeddings/embeddings.npz',document_ids=np.asarray(keys),embeddings=np.stack(vectors))
            save(base/'embeddings/plan.json',{'status':'complete','model':{'max_length':8192},'template_text':'Review:{content}',
                'panel':{'cases':cases},'mappings':{'sections':mappings},'embeddings':{'sha256':sha(base/'embeddings/embeddings.npz')}})
            save(base/'analysis/metrics.json',{'games':games});save(base/'panel.json',{'cases':cases})
            np.savez(base/'analysis/original-space.npz',vectors=np.asarray([[centers,centers]]))
            def tokenizer_only_stub(command,**kwargs):
                ep=json.loads((output/'embeddings/plan.json').read_bytes())
                for d in ep['documents']:d.update(content_tokens=len(d['content_text']),input_tokens=len(d['text']))
                save(output/'embeddings/plan.json',ep)
            with patch('run.subprocess.run',side_effect=tokenizer_only_stub):summary=prepare(base,output,512)
            self.assertEqual(summary['source_reviews'],24);self.assertEqual(summary['snippets'],48)
            ep=json.loads((output/'embeddings/plan.json').read_bytes());pv=unit(rng.normal(size=(len(ep['documents']),8)))
            np.savez(output/'embeddings/embeddings.npz',document_ids=np.asarray([d['id'] for d in ep['documents']]),embeddings=pv)
            ep.update(status='complete',embeddings={'sha256':sha(output/'embeddings/embeddings.npz')});save(output/'embeddings/plan.json',ep)
            result=analyze(output)
            self.assertEqual(result['verification']['source_coverage_and_order_replayed'],48)
            self.assertEqual(len(result['methods']),12)
            self.assertTrue((output/'report/index.html').exists())
            for row in result['methods'].values():
                self.assertEqual(len(row['top5']),12)
                for app,neighbors in enumerate(row['top5'],start=1):self.assertNotIn(app,neighbors)
