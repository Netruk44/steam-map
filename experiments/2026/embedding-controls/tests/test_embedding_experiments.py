import ast
import contextlib
import hashlib
import io
import importlib.metadata
import importlib.util
import json
import logging
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import threading
import types
from typing import List, Optional
import unittest
from unittest import mock

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import document_preparation as prep
import embedding_provenance as provenance
import embedding_templates as templates
import review_experiments as experiments
import run
import sqlite_helpers


class FakeModel:
    """One token per Unicode character; two document-only special tokens."""
    def __init__(self, max_length=4096, **kwargs):
        self.max_length, self.calls = max_length, []
    def tokenize(self, text):
        return list(text)
    def tokenize_content(self, text):
        return list(text)
    def count_document_tokens(self, text):
        return len(text)+2
    def get_max_document_chunk_length(self):
        return self.max_length
    def get_provenance(self):
        return {'model_name':'fake-test-only','max_length':self.max_length,'document_instruction':None}
    def generate_embedding_for_document(self, text):
        if self.count_document_tokens(text) > self.max_length:
            raise AssertionError('Would truncate the document')
        self.calls.append(text)
        return [len(text)/1000.,1.]
    def clear_cache(self):
        pass


APP = {'name':'Test {content}', 'platforms':{'windows':True,'linux':False,'mac':True},
       'genres':[{'description':'Strategy'}], 'categories':[{'description':'Single-player'}],
       'publishers':['Publisher'], 'developers':['Developer'],
       'short_description':'The store description stays here.', 'detailed_description':'Full store description.'}


class TemplateTests(unittest.TestCase):
    def test_current_prefix_text_and_community_tags_are_preserved(self):
        values = templates.game_values(APP,['Building','Management'])
        common = '\nGame Title: Test {content}\nSupported Platforms: windows, mac\nGame Genres: Strategy\nGame Categories: Single-player\nPublisher: Publisher\nDeveloper: Developer\nGame Tags: Building, Management\n'
        self.assertEqual(templates.load_template('description').prefix(values),common+'Game Description:\n\n')
        # The real review.txt is intentionally edited for experiments. Exercise
        # the original full-context format through an explicit fixture instead.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'review.txt'
            path.write_text('\nGame Title: {app_name}\nSupported Platforms: {platforms}\nGame Genres: {genres}\nGame Categories: {categories}\nPublisher: {publishers}\nDeveloper: {developers}\nGame Tags: {tags}\n\n------\n\nGame Description:\n\n{short_description}\n\n------\n\nGame Review:\n\n{content}')
            self.assertEqual(templates.load_template('review',path).prefix(values), common+'\n------\n\nGame Description:\n\nThe store description stays here.\n\n------\n\nGame Review:\n\n')
        self.assertEqual(templates.load_template('reviews').prefix(values), common+'\n------\n\nGame Description:\n\nThe store description stays here.\n\n------\n\nGame Reviews:\n\n')

    def test_invalid_fields_or_multiple_content_slots_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'template.txt'
            for text in ('{unknown}\n{content}','{app_name.__class__}\n{content}','{content!r}',
                         '{content}{content}','{content}\nafter','no body'):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        templates.load_template('review',path)


class PagingTests(unittest.TestCase):
    def check_coverage(self,reviews,pages):
        prep.validate_coverage(reviews,pages)
        for rid,text in reviews.items():
            slices = [text[span['source_start']:span['source_end']] for page in pages for span in page['spans'] if span['review_id']==rid]
            self.assertEqual(''.join(slices),text)
        for page in pages:
            self.assertEqual(page['review_text_token_count'],sum(span['text_token_count'] for span in page['spans']))

    def test_every_target_preserves_reviews_blanks_duplicates_and_tail(self):
        reviews = {1:'short',2:'Duplicate',3:'Duplicate',4:'',5:'  \n',6:'Sentence. '*1100,7:'漢😀'*900}
        model = FakeModel(20000)
        for target in prep.PAGE_TARGETS:
            with self.subTest(target=target):
                pages = prep.prepare_review_pages(reviews,'STORE DESCRIPTION\n',model,target,42,10)
                self.check_coverage(reviews,pages)
                self.assertTrue(all(page['input_token_count']<=20000 for page in pages))
                self.assertTrue(all(page['review_text_token_count']<=target for page in pages))
                self.assertEqual(pages[-1]['page_index'],len(pages)-1)

    def test_whole_reviews_are_kept_and_actual_prefix_separator_overhead_fits(self):
        model = FakeModel(600)
        reviews = {1:'a'*150,2:'b'*150,3:'c'*150}
        pages = prep.prepare_review_pages(reviews,'P'*150,model,512,0,10)
        self.assertEqual(len(pages),2)  # Review text alone fits, but full input does not.
        self.assertEqual(sorted(len(page['spans']) for page in pages),[1,2])
        self.check_coverage(reviews,pages)

    def test_oversized_reviews_prefer_sentence_boundaries_then_split_long_sentences(self):
        model = FakeModel(4096)
        text = 'a'*200+'. '+'b'*200+'. '+'c'*200+'.'
        pages = prep.prepare_review_pages({10:text},'',model,512,0,1)
        self.assertEqual(pages[0]['spans'][0]['source_end'],404)
        long = {10:'🙂漢'*800}
        pages = prep.prepare_review_pages(long,'prefix',model,512,0,1)
        self.check_coverage(long,pages)
        self.assertGreater(len(pages),1)

    def test_seeded_order_is_repeatable_and_independent_of_other_games(self):
        reviews = {rid:str(rid)*50 for rid in range(1,30)}
        model = FakeModel(4096)
        first = prep.prepare_review_pages(reviews,'prefix',model,512,0,10)
        self.assertEqual(first,prep.prepare_review_pages(reviews,'prefix',model,512,0,10))
        self.assertNotEqual(first,prep.prepare_review_pages(reviews,'prefix',model,512,1,10))
        prep.prepare_review_pages(reviews,'prefix',model,512,0,20)
        self.assertEqual(first,prep.prepare_review_pages(reviews,'prefix',model,512,0,10))

    def test_fresh_individual_control_uses_identical_framing_without_combining_reviews(self):
        model = FakeModel(4096)
        pages = prep.prepare_review_pages({1:'Good.',2:'Bad.'},'prefix',model,None)
        self.assertEqual([page['text'] for page in pages],['prefixGood.','prefixBad.'])
        self.assertTrue(all(page['review_count']==1 for page in pages))

    def test_context_limits_and_invalid_coverage_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError,'below --max-length'):
            prep.prepare_review_pages({1:'x'},'',FakeModel(512),512)
        with self.assertRaisesRegex(ValueError,'no room'):
            prep.prepare_document('content','prefix'*20,FakeModel(10))
        with self.assertRaisesRegex(ValueError,'missing source characters'):
            prep.validate_coverage({1:'abcd'},[{'spans':[{'review_id':1,'source_start':1,'source_end':4}]}])


@unittest.skipUnless(importlib.util.find_spec('tokenizers'), 'Optional installed tokenizers library is unavailable')
class ByteLevelBPETests(unittest.TestCase):
    def test_actual_bpe_boundaries_special_tokens_and_all_targets_without_model_downloads(self):
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
        tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        prefix = 'Game Description: A city simulation. Community tags: Building.\n'
        reviews = {1:'Loved it!',2:'Bad game.',3:'漢字🙂 and sentence boundaries. '*800,4:'',5:'  \n'}
        tokenizer.train_from_iterator([prefix,*reviews.values()],trainers.BpeTrainer(
            vocab_size=180,special_tokens=['[UNK]','[EOS]'],show_progress=False))
        tokenizer.post_processor = processors.TemplateProcessing(single='$A [EOS]',
            special_tokens=[('[EOS]',tokenizer.token_to_id('[EOS]'))])
        class Adapter:
            def tokenize(self,text): return tokenizer.encode(text).ids
            def tokenize_content(self,text): return tokenizer.encode(text,add_special_tokens=False).ids
            def count_document_tokens(self,text): return len(tokenizer.encode(text,add_special_tokens=True).ids)
            def get_max_document_chunk_length(self): return 10000
        for target in prep.PAGE_TARGETS:
            with self.subTest(target=target):
                pages = prep.prepare_review_pages(reviews,prefix,Adapter(),target,0,10)
                prep.validate_coverage(reviews,pages)
                for page in pages:
                    self.assertLessEqual(page['review_text_token_count'],target)
                    self.assertLessEqual(page['input_token_count'],10000)
                    self.assertEqual(page['input_token_count'],len(tokenizer.encode(page['text']).ids))


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.db = str(self.root/'source.db')
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            conn.executescript('''CREATE TABLE appdetails (appid INTEGER PRIMARY KEY,datajson TEXT,type TEXT,content_descriptors TEXT);
                CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT);
                CREATE TABLE gamelist (appid INTEGER PRIMARY KEY);
                CREATE TABLE app_tags (appid INTEGER,tagid INTEGER);
                CREATE TABLE tags (tagid INTEGER PRIMARY KEY,name TEXT);''')
            for appid in (10,20):
                conn.execute('INSERT INTO appdetails VALUES (?,?,?,?)',(appid,json.dumps(APP),'game','[]'))
                for index,text in enumerate(['good game','bad game','Long sentence. '*80,'',None,'duplicate','duplicate']):
                    conn.execute('INSERT INTO appreviews VALUES (?,?,?)',(appid*100+index,appid,text))
                conn.execute('INSERT INTO app_tags VALUES (?,1)',(appid,))
            conn.execute("INSERT INTO tags VALUES (1,'Community Tag')")
            conn.commit()
            sqlite_helpers.create_output_db_tables(conn)
            sqlite_helpers.insert_description_embeddings(conn,10,[[9.,9.]])
            sqlite_helpers.insert_review_embeddings(conn,1000,[[8.,8.]],10)
            sqlite_helpers.insert_review_singledocument_embeddings(conn,10,[[7.,7.]],7)
        self.legacy = self.legacy_rows()

    def legacy_rows(self):
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            return {name:list(conn.execute('SELECT * FROM '+name+' ORDER BY 1')) for name in
                    ('description_embeddings','review_embeddings','review_singledocument_embeddings')}

    def experiment(self,model=None,**kwargs):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return experiments.run_experiment(self.db,model or FakeModel(),appids=(10,),**kwargs)

    def test_schema_is_additive_and_never_backfills_historical_provenance(self):
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            sqlite_helpers.create_output_db_tables(conn)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_legacy_links').fetchone()[0],0)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_templates').fetchone()[0],0)
        self.assertEqual(self.legacy,self.legacy_rows())

    def test_preparation_resume_and_target_variants_leave_legacy_rows_untouched(self):
        model = FakeModel()
        prepared = self.experiment(model,target=512,seeds=(0,1,2),prepare_only=True)
        self.assertEqual(model.calls,[])
        self.assertEqual(prepared['prepared_batches'],3)
        generated = self.experiment(model,target=512,seeds=(0,1,2))
        self.assertEqual(generated['generated_batches'],3)
        self.assertEqual([b['batch_id'] for b in prepared['batches']],[b['batch_id'] for b in generated['batches']])
        calls = len(model.calls)
        repeat = self.experiment(model,target=512,seeds=(0,1,2))
        self.assertEqual(repeat['cached_batches'],3)
        self.assertEqual(len(model.calls),calls)
        self.experiment(model,target=1024,seeds=(0,))
        self.experiment(model,target=None)
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_batches').fetchone()[0],5)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM embedding_batches WHERE status='complete'").fetchone()[0],5)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_legacy_links').fetchone()[0],0)
            template = conn.execute('SELECT template_text FROM embedding_templates').fetchone()[0]
            self.assertIn('{short_description}',template)
            payload = json.loads(conn.execute('SELECT input_json FROM embedding_inputs LIMIT 1').fetchone()[0])
            self.assertIn('Game Tags: Community Tag',payload['text'])
            self.assertIn(APP['short_description'],payload['text'])
        self.assertEqual(self.legacy,self.legacy_rows())

    def test_source_changes_create_a_new_batch_and_keep_old_result(self):
        first = self.experiment(target=512,seeds=(0,))
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn, conn:
            conn.execute("UPDATE appreviews SET review='Changed source text' WHERE recommendationid=1000")
        second = self.experiment(target=512,seeds=(0,))
        self.assertNotEqual(first['batches'][0]['batch_id'],second['batches'][0]['batch_id'])
        self.assertEqual(first['batches'][0]['recipe_id'],second['batches'][0]['recipe_id'])

    def test_frozen_review_selection_is_exact_and_missing_ids_fail(self):
        cohort = self.root/'cohort.json'
        cohort.write_text(json.dumps({'games':[{'appid':10,'review_ids':[1000,1002]}]}))
        with contextlib.redirect_stdout(io.StringIO()):
            summary = experiments.run_experiment(self.db,FakeModel(),cohort_path=cohort,prepare_only=True)
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            snapshot = json.loads(conn.execute('SELECT source_json FROM embedding_batches WHERE batch_id=?',(summary['batches'][0]['batch_id'],)).fetchone()[0])
        self.assertEqual([r['review_id'] for r in snapshot['reviews']],[1000,1002])
        cohort.write_text(json.dumps({'games':[{'appid':10,'review_ids':[1000,9999]}]}))
        with self.assertRaisesRegex(ValueError,'frozen review IDs missing'):
            experiments.run_experiment(self.db,FakeModel(),cohort_path=cohort,prepare_only=True)

    def test_tampered_cached_input_or_vector_is_rejected(self):
        self.experiment(target=512,seeds=(0,))
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn, conn:
            key,original = conn.execute('SELECT input_id,input_json FROM embedding_inputs LIMIT 1').fetchone()
            conn.execute("UPDATE embedding_inputs SET input_json='{}' WHERE input_id=?",(key,))
        with self.assertRaisesRegex(ValueError,'Stored page differs'):
            self.experiment(target=512,seeds=(0,))
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn, conn:
            conn.execute('UPDATE embedding_inputs SET input_json=?,embedding=? WHERE input_id=?',(original,b'bad blob',key))
        with self.assertRaisesRegex(ValueError,'checksum mismatch'):
            self.experiment(target=512,seeds=(0,))

    def test_model_failure_leaves_only_a_prepared_plan(self):
        model = FakeModel()
        model.generate_embedding_for_document = mock.Mock(side_effect=RuntimeError('test model failure'))
        with self.assertRaisesRegex(RuntimeError,'test model failure'):
            self.experiment(model,target=512,seeds=(0,))
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT status FROM embedding_batches').fetchone()[0],'prepared')
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_inputs WHERE embedding IS NOT NULL').fetchone()[0],0)

    def test_new_legacy_results_get_atomic_template_links_without_touching_old_rows(self):
        model = FakeModel()
        with contextlib.redirect_stderr(io.StringIO()):
            run.update_description_embeddings(self.db,model,False)
            run.update_review_embeddings(self.db,model,False)
            run.update_review_singledocument_embeddings(self.db,model,False)
        after = self.legacy_rows()
        for table,old in self.legacy.items():
            self.assertIn(old[0],after[table])
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            links = set(conn.execute('SELECT table_name,entity_id FROM embedding_legacy_links'))
            self.assertNotIn(('review_embeddings',1000),links)
            self.assertNotIn(('description_embeddings',10),links)
            self.assertNotIn(('review_singledocument_embeddings',10),links)
            self.assertIn(('review_embeddings',1001),links)
            self.assertIn(('description_embeddings',20),links)
            self.assertIn(('review_singledocument_embeddings',20),links)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM embedding_templates').fetchone()[0],3)
            for payload, in conn.execute('SELECT input_json FROM embedding_inputs'):
                # User-edited templates can intentionally omit tags from the
                # rendered body; the source variables still retain them.
                self.assertIn('Community Tag',json.loads(payload)['variables']['tags'])

    def test_bad_provenance_rolls_back_the_embedding_insert(self):
        _,record = run.prepare_legacy(APP,['Tag'],'text','description',FakeModel(),30,'description:30')
        record['configuration']['invalid'] = float('nan')
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            with self.assertRaises(ValueError):
                sqlite_helpers.insert_description_embeddings(conn,30,[[1.,2.]],provenance=record)
            self.assertIsNone(conn.execute('SELECT 1 FROM description_embeddings WHERE appid=30').fetchone())

    def test_cli_validation_and_preparation_never_load_embedding_weights(self):
        cli = CliRunner()
        self.assertEqual(cli.invoke(run.main,['--help']).exit_code,0)
        for args in (['--review-experiment'],['--review-page-tokens','8192','--appid','10'],
                     ['--review-page-tokens','512','--single-review-doc','--appid','10'],['--prepare-only']):
            with self.subTest(args=args):
                result = cli.invoke(run.main,['--db',self.db,*args])
                self.assertEqual(result.exit_code,2,result.output)
        factory = mock.Mock(side_effect=lambda **kw:FakeModel(**kw))
        with mock.patch.dict(sys.modules,{'qwen3_model':types.SimpleNamespace(Qwen3Model=factory)}):
            result = cli.invoke(run.main,['--db',self.db,'--review-page-tokens','512','--appid','10','--page-seed','7','--prepare-only','--local-files-only',
                '--mps-pad-multiple','256','--memory-log-every','5'])
        self.assertEqual(result.exit_code,0,str(result.exception)+result.output)
        self.assertFalse(factory.call_args.kwargs['load_weights'])
        self.assertTrue(factory.call_args.kwargs['local_files_only'])
        self.assertEqual(factory.call_args.kwargs['mps_pad_multiple'],256)
        self.assertEqual(factory.call_args.kwargs['memory_log_every'],5)


class QwenDocumentGuardTests(unittest.TestCase):
    def qwen_class(self, **extra):
        tree = ast.parse((ROOT/'qwen3_model.py').read_text())
        node = next(item for item in tree.body if isinstance(item,ast.ClassDef) and item.name=='Qwen3Model')
        namespace = {'List':List,'Optional':Optional,'torch':types.SimpleNamespace(Tensor=object,__version__='test'),
            'threading':threading,'logging':logging,'json':json,'hashlib':hashlib,'Path':Path,'importlib':importlib,
            '__file__':str(ROOT/'qwen3_model.py'),**extra}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'qwen-guard-test','exec'),namespace)
        return namespace['Qwen3Model']

    def test_strict_document_embedding_refuses_truncation_before_inference(self):
        qwen = self.qwen_class()
        model = qwen.__new__(qwen)
        model.model = object()
        model.max_length = 4
        model._tokenizer_lock = threading.Lock()
        model.tokenizer = types.SimpleNamespace(encode=lambda text,**kw:list(text))
        with self.assertRaisesRegex(ValueError,'refusing to truncate'):
            model._embed_texts(['too long'],strict=True)
        model.model = None
        with self.assertRaisesRegex(RuntimeError,'no embedding weights'):
            model._embed_texts(['short'],strict=True)

    def test_resolved_revision_is_shared_and_prepare_generate_recipe_matches(self):
        def config_factory(*args,**kwargs):
            config = types.SimpleNamespace(_commit_hash='resolved-commit',max_position_embeddings=32768,mutation=False)
            config.to_dict = lambda:{'model_type':'test','mutation':config.mutation}
            return config
        config = types.SimpleNamespace(from_pretrained=mock.Mock(side_effect=config_factory))
        def tokenizer_factory(*args,**kwargs):
            return types.SimpleNamespace(backend_tokenizer=types.SimpleNamespace(to_str=lambda:'stable tokenizer'),
                special_tokens_map={},padding_side='left',name_or_path='test',
                encode=lambda text,add_special_tokens=True,**kw:list(text)+(['special'] if add_special_tokens else []))
        tokenizer = types.SimpleNamespace(from_pretrained=mock.Mock(side_effect=tokenizer_factory))
        def model_factory(*args,**kwargs):
            kwargs['config'].mutation = True  # AutoModel can mutate its supplied config.
            return types.SimpleNamespace(eval=lambda:None)
        weights = types.SimpleNamespace(from_pretrained=mock.Mock(side_effect=model_factory))
        qwen = self.qwen_class(AutoConfig=config,AutoTokenizer=tokenizer,AutoModel=weights)
        prepared = qwen(model_name='test',revision='main',max_length=4096,load_weights=False)
        self.assertFalse(weights.from_pretrained.called)
        generated = qwen(model_name='test',revision='main',max_length=4096,load_weights=True)
        self.assertEqual(prepared.get_provenance(),generated.get_provenance())
        self.assertEqual(tokenizer.from_pretrained.call_args.kwargs['revision'],'resolved-commit')
        self.assertEqual(weights.from_pretrained.call_args.kwargs['revision'],'resolved-commit')
        self.assertEqual(prepared.count_document_tokens('abc'),4)
        self.assertEqual(len(prepared.tokenize_content('abc')),3)
        generated.memory_log_every=10
        self.assertEqual(prepared.get_provenance(),generated.get_provenance())
        generated.mps_pad_multiple=256
        self.assertNotEqual(prepared.get_provenance(),generated.get_provenance())

    def test_valid_document_encoding_never_requests_implicit_truncation(self):
        embedding = types.SimpleNamespace()
        embedding.detach = lambda:embedding
        embedding.cpu = lambda:embedding
        torch_stub = types.SimpleNamespace(Tensor=object,inference_mode=contextlib.nullcontext)
        qwen = self.qwen_class(torch=torch_stub,F=types.SimpleNamespace(normalize=lambda *a,**k:embedding),
                               last_token_pool=lambda *a:embedding)
        class Batch(dict):
            def to(self,device):
                return self
        class Weights:
            device = 'test'
            def __call__(self,**kwargs):
                self.options = kwargs
                return types.SimpleNamespace(last_hidden_state=None)
        class Tokenizer:
            def encode(self,text,**kwargs):
                return list(text)
            def __call__(self,texts,**kwargs):
                self.options = kwargs
                return Batch(attention_mask=None)
        model = qwen.__new__(qwen)
        model.model,model.max_length,model._tokenizer_lock,model.tokenizer = Weights(),10,threading.Lock(),Tokenizer()
        self.assertIs(model._embed_texts(['fits'],strict=True),embedding)
        self.assertFalse(model.tokenizer.options['truncation'])
        self.assertNotIn('max_length',model.tokenizer.options)
        self.assertFalse(model.model.options['use_cache'])
        self.assertTrue(model.model.options['return_dict'])

    def test_mps_padding_is_bounded_masked_and_does_not_truncate_source(self):
        embedding = types.SimpleNamespace(detach=lambda:embedding,cpu=lambda:embedding)
        torch_stub = types.SimpleNamespace(Tensor=object,inference_mode=contextlib.nullcontext)
        qwen = self.qwen_class(torch=torch_stub,F=types.SimpleNamespace(normalize=lambda *args,**kwargs:embedding),last_token_pool=lambda *args:embedding)
        class Batch(dict):
            def to(self,device):return self
        class Tokenizer:
            padding_side='left'
            def encode(self,text,**kwargs):return list(text)
            def __call__(self,texts,**kwargs):self.options = kwargs;self.used_padding_side=self.padding_side;return Batch(attention_mask=None)
        model=qwen.__new__(qwen)
        model.model=types.SimpleNamespace(device=types.SimpleNamespace(type='mps'))
        model.max_length=4096;model.mps_pad_multiple=128;model.tokenizer=Tokenizer();model._tokenizer_lock=threading.Lock()
        model.clear_cache=mock.Mock();model._forward_embeddings=mock.Mock(return_value=embedding)
        model._embed_texts(['a'*2053],strict=True)
        self.assertEqual(model.tokenizer.options['padding'],'max_length')
        self.assertEqual(model.tokenizer.options['max_length'],2176)
        self.assertFalse(model.tokenizer.options['truncation'])
        self.assertEqual(model.tokenizer.used_padding_side,'right')
        self.assertEqual(model.tokenizer.padding_side,'left')
        model.clear_cache.assert_called_once()
        model.max_length=2100
        model._embed_texts(['a'*2099],strict=True)
        self.assertEqual(model.tokenizer.options['max_length'],2100)
        with self.assertRaisesRegex(ValueError,'refusing to truncate'):model._embed_texts(['a'*2101],strict=True)
        model._forward_embeddings.side_effect=RuntimeError('forward failed')
        with self.assertRaisesRegex(RuntimeError,'forward failed'):model._embed_texts(['x'],strict=True)
        self.assertEqual(model.clear_cache.call_count,3)  # No forward/cleanup for rejected input.

    def test_mps_memory_log_reports_driver_and_live_bytes_after_cleanup(self):
        qwen=self.qwen_class()
        model=qwen.__new__(qwen)
        class Tokenizer:
            padding_side='left'
            def encode(self,text,**kwargs):return list(text)
            def __call__(self,*args,**kwargs):return types.SimpleNamespace(to=lambda device:None)
        model.model=types.SimpleNamespace(device=types.SimpleNamespace(type='mps'))
        model.max_length=4096;model.mps_pad_multiple=128;model.memory_log_every=10
        model.tokenizer=Tokenizer();model._tokenizer_lock=threading.Lock()
        model._forward_embeddings=mock.Mock(return_value='CPU result')
        model.clear_cache=mock.Mock()
        model.memory_stats=mock.Mock(side_effect=lambda:{'live_tensor_bytes':1024,'driver_allocated_bytes':2048})
        with self.assertLogs(level='INFO') as logs:model._embed_texts(['x'*2053],strict=True)
        self.assertIn('"actual_tokens": 2053',logs.output[0])
        self.assertIn('"padded_tokens": 2176',logs.output[0])
        self.assertIn('"driver_allocated_bytes": 2048',logs.output[0])
        model.clear_cache.assert_called_once()

    def test_mps_cleanup_synchronizes_before_releasing_allocator_memory(self):
        order=[]
        torch_stub=types.SimpleNamespace(Tensor=object,
            cuda=types.SimpleNamespace(is_available=lambda:False),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda:True)),
            mps=types.SimpleNamespace(synchronize=lambda:order.append('sync'),empty_cache=lambda:order.append('empty')))
        qwen=self.qwen_class(torch=torch_stub,gc=types.SimpleNamespace(collect=lambda:order.append('gc')))
        qwen.clear_cache()
        self.assertEqual(order,['gc','sync','empty'])


if __name__ == '__main__':
    unittest.main()
