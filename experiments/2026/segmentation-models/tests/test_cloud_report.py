from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_cloud_sections import summary


class CloudReportTests(unittest.TestCase):
    def test_rejected_copies_do_not_count_as_successful_sections(self):
        common={'method':'copy','shots':0,'seconds':1}
        data={'results':[
            {**common,'status':'complete','chunks':[{'text':'original'}],'copy_check':{'source_preserved':True,'format_errors':[]}},
            {**common,'status':'failed','copy_check':{'source_preserved':False,'modification_kind':'whitespace_only','format_errors':[]}},
            {**common,'status':'failed'}]}
        row=summary(data)['copy']['0']
        self.assertEqual(row['attempts'],3);self.assertEqual(row['accepted'],1);self.assertEqual(row['sections_accepted_only'],1)
        self.assertEqual(row['copy_outputs_checked'],2);self.assertEqual(row['modification_rate_of_checked_copies'],0.5)
        self.assertEqual(row['other_failures'],1)

    def test_marker_errors_are_not_reported_as_source_modifications(self):
        row=summary({'results':[{'method':'copy','shots':4,'status':'failed','seconds':1,
            'copy_check':{'source_preserved':True,'format_errors':['trailing_separator']}}]})['copy']['4']
        self.assertEqual(row['marker_rule_failures'],1);self.assertEqual(row['modified_copies'],0)
        self.assertEqual(row['modification_rate_of_checked_copies'],0)


if __name__=='__main__':unittest.main()
