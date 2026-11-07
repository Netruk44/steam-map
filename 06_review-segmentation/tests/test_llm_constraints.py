import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from llm_constraints import BoundaryJSON,CopyConstraint,candidates,ids_to_offsets,marked_source,reconstruct,safe_token_offsets


class LLMConstraintTests(unittest.TestCase):
    def test_copy_cannot_reorder_duplicate_drop_or_end_early(self):
        state=CopyConstraint([1,2,3],9,{1:1,2:2})
        self.assertEqual(state.allowed(),(1,))
        with self.assertRaises(ValueError):state.advance(2)
        state.advance(1);state.advance(9)
        self.assertEqual(state.allowed(),(2,))
        with self.assertRaises(ValueError):state.advance(9)
        with self.assertRaises(ValueError):state.verify()
        state.advance(2);state.advance(3);state.verify()
        self.assertEqual(state.boundaries,[1]);self.assertEqual(state.allowed(),())

    def test_source_separator_is_consumed_without_ambiguous_insert(self):
        state=CopyConstraint([1,9,2],9,{1:1,2:3})
        state.advance(1);self.assertEqual(state.allowed(),(9,));state.advance(9)
        state.advance(9);state.advance(2);state.verify()
        self.assertEqual([a['action'] for a in state.actions],['copy','copy','insert_separator','copy'])

    def test_json_constraint_only_accepts_sorted_unique_known_ids(self):
        state=BoundaryJSON(12)
        for text in ('{"boundary_ids":[]}','{"boundary_ids":[1,3,12]}'):
            for i in range(len(text)+1):self.assertTrue(state.viable(text[:i]),text[:i])
        for body in ('[0]}','[13]}','[1,1]}','[3,2]}','[01]}','[1,]}','[true]}'):
            self.assertFalse(state.viable('{"boundary_ids":'+body),body)
        state.advance('{"boundary_ids":[1,12]}');self.assertTrue(state.complete)
        with self.assertRaises(ValueError):state.advance('more')

    def test_empty_candidate_list_still_has_a_complete_valid_output(self):
        state=BoundaryJSON(0);state.advance('{"boundary_ids":[]}');self.assertTrue(state.complete)
        self.assertFalse(state.viable('{"boundary_ids":[1'))

    def test_ids_round_trip_original_whitespace_and_unicode_once(self):
        text='Good.\r\n\n  But e\u0301 is slow.  '
        positions=candidates(text);offsets=ids_to_offsets(json.dumps({'boundary_ids':[1,3]}),positions)
        chunks=reconstruct(text,offsets)
        self.assertEqual(''.join(c['text'] for c in chunks),text)
        self.assertEqual(chunks[0]['start'],0);self.assertEqual(chunks[-1]['end'],len(text))
        marked=marked_source(text,positions)
        self.assertIn('⟦B1⟧But',marked)
        for ids in ([1,1],[2,1],[True],[999]):
            with self.assertRaises(ValueError):ids_to_offsets(json.dumps({'boundary_ids':ids}),positions)

    def test_token_offsets_reject_partial_utf8_and_source_normalization(self):
        source='éx';raw=source.encode();ids=list(raw)
        decode=lambda values:bytes(values).decode('utf8',errors='replace')
        offsets=safe_token_offsets(source,ids,decode)
        self.assertNotIn(1,offsets);self.assertEqual(offsets[2],1)
        with self.assertRaises(ValueError):safe_token_offsets(source,ids,lambda values:decode(values).upper())

    def test_source_content_prevents_whitespace_only_chunks(self):
        state=CopyConstraint([1,2,3,4],9,{1:1,2:2,3:3},source_text='a  b')
        state.advance(1);state.advance(9);state.advance(2)
        self.assertNotIn(9,state.allowed());state.advance(3);self.assertNotIn(9,state.allowed())
        state.advance(4);state.verify()
        tail=CopyConstraint([1,2],9,{1:1},source_text='a\n')
        tail.advance(1);self.assertEqual(tail.allowed(),(2,))

    def test_sparse_candidates_are_explicit_choices_not_forced_splits(self):
        text='Good game. But slow, and expensive.\nNext paragraph.'
        sparse=candidates(text,'punctuation-lines')
        self.assertEqual([text[p['offset']:].split()[0] for p in sparse],['But','and','Next'])
        self.assertLess(len(sparse),len(candidates(text)))
        self.assertEqual(reconstruct(text,ids_to_offsets('{"boundary_ids":[]}',sparse))[0]['text'],text)

    def test_incremental_json_acceptance_matches_whole_prefix_language(self):
        import itertools
        for n in range(6):
            for size in range(n+1):
                for subset in itertools.combinations(range(1,n+1),size):
                    text='{"boundary_ids":['+','.join(map(str,subset))+']}'
                    state=BoundaryJSON(n)
                    for char in text:
                        self.assertTrue(state.accepts(char));self.assertTrue(state.viable(state.text+char));state.advance(char)
                    self.assertTrue(state.complete)


if __name__=='__main__':unittest.main()
