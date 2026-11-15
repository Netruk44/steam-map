"""Unicode diagnostics, exact-version cache reuse and report-only catalogue scans."""
import test_paths
import hashlib
import importlib.util
import json
import random
import unittest
from unittest.mock import patch
from pathlib import Path
import test_incremental as fixtures
from common import connect, digest, meta

HAS_REGEX = importlib.util.find_spec('regex') is not None
if HAS_REGEX:
    import input_quality as quality
    from quality_audit import audit, recover_partial


@unittest.skipUnless(HAS_REGEX,'Run Unicode tests in the existing embedding or MLX environment (regex required)')
class MetricTests(unittest.TestCase):
    def found(self,text):
        return quality.reasons(quality.metrics(text))

    def test_stacked_marks_and_raw_text_preservation(self):
        text='I'+('\u0301'*200)+' must expand the factory'
        before=text.encode()
        self.assertIn('stacked_combining_marks',self.found(text))
        self.assertEqual(text.encode(),before)

    def test_braille_art_with_caption(self):
        text=('⣿⣷⣯⣀⠀'*20+'\n')*5+'Average player'
        self.assertEqual(set(self.found(text)),{'drawing_dominated_review','nonword_dominated_review'})

    def test_emoji_grids_and_keycaps_are_nonword_not_numbers(self):
        for text in ['😀'*80, '1️⃣2️⃣3️⃣4️⃣5️⃣'*20, '🇺🇸'*80, 'ℹ'*80]:
            m=quality.metrics(text)
            self.assertEqual(m['letter_or_number_graphemes'],0)
            self.assertIn('nonword_dominated_review',quality.reasons(m))

    def test_legitimate_scripts_accents_checklists_and_prose_with_emoji(self):
        controls=['Cafe\u0301 cre\u0300me. Un tre\u0300s bon jeu.\n',
                  'هٰذِهِ لُعْبَةٌ جَمِيلَةٌ وَمُمْتِعَةٌ\n',
                  'यह खेल बहुत अच्छा है। मुझे इसकी कहानी पसंद आई।\n',
                  'このゲームはとても面白いです。操作と音楽が好きです。\n',
                  '---{ Graphics }---\n☐ Beautiful\n☑ Good\n☐ Bad\n',
                  'Wonderful music 🎵 and excellent controls 👍.\n']
        for text in controls:
            self.assertEqual(self.found(text*20),[],text)

    def test_nfc_makes_decomposed_and_precomposed_accents_equivalent(self):
        self.assertEqual(quality.metrics('Cafe\u0301 '*30),quality.metrics('Café '*30))

    def test_nonword_threshold_strict_majority_and_minimum(self):
        self.assertEqual(self.found('!'*39),[])
        self.assertIn('nonword_dominated_review',self.found('!'*40))
        self.assertEqual(self.found('a'*10+'!'*30),[])
        self.assertIn('nonword_dominated_review',self.found('a'*9+'!'*31))
        self.assertEqual(self.found('a'*20+'!'*20),[])
        self.assertEqual(self.found('👍👍👍'),[])
        self.assertEqual(self.found(' \t\r\n'),[])

    def test_ascii_fast_path_matches_grapheme_reference_including_control_whitespace(self):
        rng=random.Random(0)
        chars='abcXYZ01239 !?\n\r\t\x1c\x1f'
        for _ in range(50):
            text=''.join(rng.choice(chars) for _ in range(150))
            clusters=[g for g in quality.GRAPHEMES.findall(text) if not g.isspace()]
            m=quality.metrics(text)
            self.assertEqual(m['nonspace_graphemes'],len(clusters))
            self.assertEqual(m['letter_or_number_graphemes'],sum(bool(quality.WORD.search(g)) for g in clusters))


@unittest.skipUnless(HAS_REGEX,'Run Unicode tests in the existing embedding or MLX environment (regex required)')
class AuditTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete

    def text(self,key,text):
        with connect(self.run) as db:
            db.execute('UPDATE reviews SET text=?,sha=? WHERE id=?',(text,digest(text),key));db.commit()

    def data(self,output=None):
        root=output or self.run/'input-quality-audit'
        path=root/'candidates.jsonl'
        return [json.loads(x) for x in path.read_text().splitlines()]

    def test_report_only_preserves_all_pipeline_rows_and_metadata(self):
        self.complete()
        self.text('1-10','I'+('\u0301'*200)+' must expand the factory')
        self.text('1-11','I'+('\u0301'*200)+' must expand the factory')
        def snapshot():
            with connect(self.run,readonly=True) as db:
                tables=['meta','reviews','segments','attempts','pages','vectors','profiles','profile_inputs','review_quarantine']
                return {t:[tuple(r) for r in db.execute(f'SELECT * FROM {t}')] for t in tables}
        before=snapshot();result=audit(self.run,batch_size=2)
        self.assertEqual(snapshot(),before)
        self.assertEqual(result['flagged_reviews'],2)
        self.assertEqual(result['evaluated_unique_texts'],2)
        self.assertEqual({r['id'] for r in self.data()},{'1-10','1-11'})
        self.assertTrue((self.run/'input-quality-audit/index.html').exists())
        for r in self.data():
            self.assertEqual(digest(r['text']),r['text_sha256'])
            self.assertEqual(r['policy_sha256'],result['policy_sha256'])

    def test_repeated_scan_reuses_checks_and_edited_text_is_rechecked(self):
        self.text('1-10','!'*100)
        first=audit(self.run)
        with patch('quality_audit.metrics',side_effect=AssertionError('Unchanged sources must reuse checks')):
            again=audit(self.run)
        self.assertEqual(again['evaluated_unique_texts'],0)
        self.assertEqual(first['flagged_reviews'],again['flagged_reviews'])
        self.text('1-10','Ordinary factory review. Useful conveyors and good controls.')
        updated=audit(self.run)
        self.assertEqual(updated['evaluated_unique_texts'],1)
        self.assertEqual(updated['flagged_reviews'],0)
        self.assertEqual(self.data(),[])

    def test_new_review_is_not_skipped_by_completed_report(self):
        audit(self.run)
        with connect(self.run) as db:
            t='😀'*100
            db.execute('INSERT INTO reviews(id,appid,recommendationid,text,sha) VALUES (?,?,?,?,?)',('1-1001',1,1001,t,digest(t)));db.commit()
        result=audit(self.run)
        self.assertEqual(result['scanned_reviews'],13)
        self.assertEqual(result['evaluated_unique_texts'],1)
        self.assertEqual([r['id'] for r in self.data()],['1-1001'])

    def test_policy_version_change_uses_separate_cache(self):
        first=audit(self.run)
        with patch.dict(quality.POLICY,{'version':999}):
            updated=audit(self.run)
        self.assertNotEqual(first['policy_sha256'],updated['policy_sha256'])
        self.assertGreater(updated['evaluated_unique_texts'],0)

    def test_quarantined_scope_is_explicit_and_no_new_exclusion_is_applied(self):
        from quarantine import apply_panel
        self.text('1-10','!'*100)
        panel=self.root/'panel.jsonl'
        panel.write_text(json.dumps({'id':'1-10','text_sha256':digest('!'*100)})+'\n')
        apply_panel(self.run,panel,'Existing fixture exclusion')
        result=audit(self.run)
        self.assertEqual(result['scanned_reviews'],11)
        self.assertEqual(result['flagged_reviews'],0)
        all_result=audit(self.run,include_quarantined=True)
        self.assertEqual(all_result['flagged_reviews'],1)
        with connect(self.run,readonly=True) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_quarantine').fetchone()[0],1)

    def test_interruption_flushes_partial_report_and_resumes_cached_work(self):
        self.text('1-10','!'*100);self.text('1-11','?'*100)
        original=quality.metrics;calls=[]
        def interrupted(text):
            calls.append(text)
            if len(calls)==2:raise KeyboardInterrupt()
            return original(text)
        with patch('quality_audit.metrics',side_effect=interrupted),self.assertRaises(KeyboardInterrupt):
            audit(self.run,batch_size=1)
        output=self.run/'input-quality-audit'
        summary=json.loads((output/'summary.json').read_text())
        self.assertEqual(summary['status'],'interrupted')
        self.assertEqual(summary['scanned_reviews'],1)
        self.assertEqual(summary['flagged_reviews'],1)
        self.assertTrue((output/'candidates.partial.jsonl').exists())
        self.assertEqual(json.loads((output/'progress.json').read_text())['status'],'interrupted')
        seen=[]
        def resumed(text):seen.append(text);return original(text)
        with patch('quality_audit.metrics',side_effect=resumed):result=audit(self.run,batch_size=1)
        self.assertNotIn('!'*100,seen)
        self.assertEqual(result['flagged_reviews'],2)
        self.assertEqual(len(self.data()),2)

    def test_partial_recovery_recounts_saved_rows_and_truncates_incomplete_tail(self):
        path=self.root/'partial.jsonl'
        row={'id':'1-10','appid':1,'label':'Game 1','reasons':['nonword_dominated_review']}
        valid=(json.dumps(row)+'\n').encode()
        path.write_bytes(valid+b'{"id":')
        counts,games,labels=recover_partial(path)
        self.assertEqual(dict(counts),{'nonword_dominated_review':1})
        self.assertEqual(dict(games),{1:1})
        self.assertEqual(labels,{1:'Game 1'})
        self.assertEqual(path.read_bytes(),valid)

    def test_sanitization_drafts_include_mixed_sources_without_quality_flagging(self):
        text='An excellent factory game. '*30+'A'+('\u0301'*8)+' like it.'
        self.text('1-10',text)
        result=audit(self.run)
        self.assertEqual(result['flagged_reviews'],0)
        self.assertEqual(result['sanitization_candidates'],1)
        rows=[json.loads(x) for x in (self.run/'input-quality-audit/sanitized-reviews.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['reasons'],[])
        self.assertEqual(rows[0]['sanitization']['sanitized_text'],text.replace('\u0301',''))
        self.assertTrue((self.run/'input-quality-audit/sanitization/index.html').exists())
        with connect(self.run,readonly=True) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0],text)
        again=audit(self.run)
        self.assertEqual(again['evaluated_unique_texts'],0)
        self.assertEqual(again['sanitization_candidates'],1)

    def test_empty_draft_is_reported_without_quarantine_or_embedding(self):
        self.text('1-10','\u0301'*20)
        result=audit(self.run)
        self.assertEqual(result['sanitization_candidates'],1)
        self.assertEqual(result['empty_sanitization_drafts'],1)
        rows=[json.loads(x) for x in (self.run/'input-quality-audit/sanitized-reviews.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['sanitization']['status'],'empty_after_sanitization')
        with connect(self.run,readonly=True) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_quarantine').fetchone()[0],0)

    def test_partial_draft_report_and_cache_survive_interruption(self):
        self.text('1-10','I'+('\u0301'*20)+' factory')
        self.text('1-11','A'+('\u0301'*30)+' factory')
        original=quality.metrics;seen=[]
        def interrupted(text):
            if text.startswith('A'):raise KeyboardInterrupt()
            return original(text)
        with patch('quality_audit.metrics',side_effect=interrupted),self.assertRaises(KeyboardInterrupt):audit(self.run,batch_size=1)
        root=self.run/'input-quality-audit'
        summary=json.loads((root/'summary.json').read_text())
        self.assertEqual(summary['status'],'interrupted')
        self.assertEqual(summary['sanitization_candidates'],1)
        self.assertEqual(len((root/'sanitized-reviews.partial.jsonl').read_text().splitlines()),1)
        with patch('quality_audit.metrics',wraps=original) as check:result=audit(self.run)
        self.assertNotIn('I'+('\u0301'*20)+' factory',[x.args[0] for x in check.call_args_list])
        self.assertEqual(result['sanitization_candidates'],2)

    def test_bad_hash_is_rejected_and_failed_status_written(self):
        with connect(self.run) as db:
            db.execute('UPDATE reviews SET sha="incorrect" WHERE id="1-10"');db.commit()
        with self.assertRaisesRegex(ValueError,'checksum'):audit(self.run)
        output=self.run/'input-quality-audit'
        self.assertEqual(json.loads((output/'progress.json').read_text())['status'],'failed')

    def test_quality_audit_rejects_unrelated_existing_output(self):
        output=self.root/'unrelated';output.mkdir();(output/'index.html').write_text('Keep this page')
        with self.assertRaisesRegex(ValueError,'not empty'):audit(self.run,output=output)
        self.assertEqual((output/'index.html').read_text(),'Keep this page')

    def test_quality_audit_rejects_source_or_asset_output(self):
        for output in [self.run,self.run/'assets',self.run/'assets/subdir']:
            with self.assertRaisesRegex(ValueError,'separate quality report'):audit(self.run,output=output)


if __name__=='__main__':unittest.main()
