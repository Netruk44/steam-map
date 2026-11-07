import json
import re
import unittest
from retrieve_profile_passages import best_distinct
from render_profile_report import render

class PassageOwnershipTests(unittest.TestCase):
    def test_exclude_whole_source_and_keep_distinct_reviews(self):
        rows=[{'case_id':c,'section_index':i} for c,i in [('q',0),('q',1),('a',0),('a',1),('b',0)]]
        result=best_distinct([1,.99,.8,.9,.7],rows,exclude='q')
        self.assertEqual([(r['case_id'],r['section_index']) for r in result],[('a',1),('b',0)])

    def test_review_text_is_safe_lossless_inline_json(self):
        text='</script><img src=x onerror=alert(1)> & <script>\u2028🐱'
        html=render({'text':text})
        payload=re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.S).group(1)
        self.assertNotIn('<',payload);self.assertNotIn('&',payload)
        self.assertEqual(json.loads(payload)['text'],text)
