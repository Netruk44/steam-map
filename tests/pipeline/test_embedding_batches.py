"""Batched vector durability, bounded grouping and resume with synthetic inputs."""
import test_paths
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_pipeline as fixtures
from common import connect, digest, meta, stage
from embed import embed_pages
from page_embedding import PageBatchEncoder


class EmbeddingBatchTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown

    def pages(self, db, sizes, duplicate=False):
        template = json.loads((self.run/'assets/config/embedding.json').read_text())['template_text']
        texts = {}
        for i, count in enumerate(sizes):
            body = f'Page {i}: '+'text '*count
            text = template.replace('{content}',body)
            key = digest(text)
            texts[text] = count
            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                (f'1:{i}',1,i,body,count,count,0,'[]',key))
            if duplicate:
                db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                    (f'2:{i}',2,i,body,count,count,0,'[]',key))
        db.commit()
        return texts

    @staticmethod
    def vector(text):
        return np.random.default_rng(int(digest(text)[:8],16)).normal(size=8).astype('<f4')

    def test_deduplicated_length_batches_and_bytewise_resume_with_new_batch_size(self):
        calls=[]
        with connect(self.run) as db:
            texts=self.pages(db,[12,300,25,1200,90,32,780,40,100],duplicate=True)
            def batch(values,counts):
                calls.append((values,counts))
                return np.stack([self.vector(t) for t in values])
            with stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode_batch=batch,batch_size=4,max_batch_tokens=1024,lookahead=5)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],18)
            before=[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')]
            self.assertEqual(len(before),9)
            self.assertEqual({t for values,_ in calls for t in values},set(texts))
            self.assertEqual(sum(len(values) for values,_ in calls),9)
            for values,counts in calls:
                self.assertEqual(counts,[texts[t] for t in values])
                self.assertEqual(counts,sorted(counts))
                padded=((max(counts)+127)//128)*128
                self.assertTrue(len(values)==1 or len(values)*padded<=1024)
                self.assertLessEqual(len(values),4)
            def forbidden(*args):self.fail('Cached vectors must not be regenerated')
            embed_pages(db,self.run,encode_batch=forbidden,batch_size=2,lookahead=2)
            self.assertEqual(before,[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')])

    def test_interrupted_inference_keeps_prior_batch_and_no_partial_next_batch(self):
        with connect(self.run) as db:
            self.pages(db,[50]*7)
            calls=[]
            def interrupted(values,counts):
                calls.append(values)
                if len(calls)==2:raise KeyboardInterrupt()
                return np.stack([self.vector(t) for t in values])
            with self.assertRaises(KeyboardInterrupt),stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode_batch=interrupted,batch_size=2)
            prior=[tuple(r) for r in db.execute('SELECT * FROM vectors ORDER BY document_sha')]
            self.assertEqual(len(prior),2)
            seen=[]
            def resumed(values,counts):
                seen.extend(values)
                return np.stack([self.vector(t) for t in values])
            with stage(db,self.run,'embedding'):
                embed_pages(db,self.run,encode_batch=resumed,batch_size=4)
            self.assertEqual(len(seen),5)
            for row in prior:
                self.assertEqual(tuple(db.execute('SELECT * FROM vectors WHERE document_sha=?',(row[0],)).fetchone()),row)

    def test_invalid_batch_and_mid_insert_failure_are_atomic_with_dimension(self):
        with connect(self.run) as db:
            self.pages(db,[50,50,50])
            def invalid(values,counts):
                matrix=np.ones((len(values),8),dtype='<f4');matrix[-1,0]=np.nan
                return matrix
            with self.assertRaisesRegex(ValueError,'Invalid generated'):
                embed_pages(db,self.run,encode_batch=invalid,batch_size=3)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],0)
            self.assertIsNone(meta(db,'vector_dimension'))
            last=db.execute('SELECT document_sha FROM pages ORDER BY document_sha DESC LIMIT 1').fetchone()[0]
            db.execute("CREATE TRIGGER fail_batch BEFORE INSERT ON vectors WHEN NEW.document_sha='"+last+"' BEGIN SELECT RAISE(ABORT,'injected write failure'); END")
            db.commit()
            import sqlite3
            with self.assertRaisesRegex(sqlite3.IntegrityError,'injected write failure'):
                embed_pages(db,self.run,encode_batch=lambda texts,n:np.stack([self.vector(t) for t in texts]),batch_size=3)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],0)
            self.assertIsNone(meta(db,'vector_dimension'))

    def test_shape_dimension_checksum_and_context_guards(self):
        with connect(self.run) as db:
            self.pages(db,[50,60])
            with self.assertRaisesRegex(ValueError,'Invalid generated'):
                embed_pages(db,self.run,encode_batch=lambda t,n:np.ones((1,8)),batch_size=2)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],0)
            embed_pages(db,self.run,encode_batch=lambda t,n:np.ones((len(t),8)),batch_size=2)
            db.execute('UPDATE vectors SET vector=? WHERE document_sha=(SELECT MIN(document_sha) FROM vectors)',(b'corrupt',));db.commit()
            with self.assertRaisesRegex(ValueError,'checksum'):
                embed_pages(db,self.run,None)
            db.execute('DELETE FROM vectors');db.execute('UPDATE pages SET input_tokens=9000');db.commit()
            with self.assertRaisesRegex(ValueError,'exceeds context'):
                embed_pages(db,self.run,encode_batch=lambda *args:self.fail('Oversized page reached encoder'),batch_size=2)


class PageEncoderTests(unittest.TestCase):
    def model(self, lengths, fail=False, context=8192):
        from types import SimpleNamespace
        import threading
        class Tensor:
            def __init__(self,array):self.array=np.asarray(array)
            @property
            def shape(self):return self.array.shape
            def sum(self,dim):return Tensor(self.array.sum(axis=dim))
            def tolist(self):return self.array.tolist()
        class Batch(dict):
            def to(self,device):return self
        class Tokenizer:
            padding_side='left'
            calls=0
            def __call__(self,texts,**kw):
                self.calls+=1
                if kw['truncation'] is not False:raise AssertionError('Unexpected truncation')
                if self.padding_side!='right':raise AssertionError('MPS input must right-pad')
                width=kw['max_length']
                mask=np.zeros((len(texts),width),dtype=np.int64)
                for row,text in enumerate(texts):mask[row,:lengths[text]]=1
                return Batch(input_ids=Tensor(mask),attention_mask=Tensor(mask))
        model=SimpleNamespace(model=SimpleNamespace(device=SimpleNamespace(type='mps')),mps_pad_multiple=128,
            max_length=context,_tokenizer_lock=threading.Lock(),tokenizer=Tokenizer(),cleanups=0,forwards=0)
        def forward(batch):
            model.forwards+=1
            if fail:raise RuntimeError('synthetic forward failure')
            return SimpleNamespace(numpy=lambda:np.ones((batch['input_ids'].shape[0],8),dtype='<f4'))
        def cleanup():model.cleanups+=1
        model._forward_embeddings=forward;model.clear_cache=cleanup
        return model

    def test_single_tokenization_mask_verification_and_cleanup(self):
        model=self.model({'a':3,'b':10})
        encoder=PageBatchEncoder(model)
        result=encoder(['a','b'],[3,10])
        self.assertEqual(result.shape,(2,8))
        self.assertEqual((model.tokenizer.calls,model.forwards,model.cleanups),(1,1,1))
        self.assertEqual(model.tokenizer.padding_side,'left')
        self.assertEqual(encoder.last_batch['padded_tokens'],256)
        with self.assertRaisesRegex(ValueError,'differs from fresh'):
            encoder(['a','b'],[4,10])
        self.assertEqual(model.forwards,1)
        self.assertEqual(model.tokenizer.padding_side,'left')

    def test_failed_forward_still_releases_inputs_and_runs_cleanup(self):
        model=self.model({'a':3},fail=True)
        with self.assertRaisesRegex(RuntimeError,'forward failure'):
            PageBatchEncoder(model)(['a'],[3])
        self.assertEqual((model.forwards,model.cleanups),(1,1))

    def test_padding_caps_at_context_and_oversize_rejected_before_tokenization(self):
        model=self.model({'a':999},context=1000)
        encoder=PageBatchEncoder(model)
        encoder(['a'],[999])
        self.assertEqual(encoder.last_batch['padded_length'],1000)
        with self.assertRaisesRegex(ValueError,'exceeds context'):
            encoder(['a'],[1001])
        self.assertEqual(model.tokenizer.calls,1)


if __name__=='__main__':unittest.main()
