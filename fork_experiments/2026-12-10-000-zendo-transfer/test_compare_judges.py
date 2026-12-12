import unittest
from compare_judges import parse_labels,paired_summary,verified_resume
import hashlib
import tempfile
from pathlib import Path

class JudgeComparisonTests(unittest.TestCase):
    def test_resume_verifies_saved_artifacts_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'sample.json').write_text('saved sample')
            manifest=dict(artifact_dir=td,files={'sample.json':hashlib.sha256(b'saved sample').hexdigest()})
            self.assertEqual(verified_resume(manifest),root)
            (root/'sample.json').write_text('changed')
            with self.assertRaises(ValueError):verified_resume(manifest)

    def test_missing_duplicate_and_unknown_labels_are_invalid(self):
        self.assertEqual(parse_labels('1: RULE\n2: OTHER\n3: NONE',3),['RULE','OTHER','NONE'])
        self.assertEqual(parse_labels('1: RULE\n1: NONE\n2: YES',3),['INVALID']*3)

    def test_duplicates_keep_original_sample_weight(self):
        rows=[dict(text='a',checkpoint='c'),dict(text='a',checkpoint='c'),dict(text='b',checkpoint='d')]
        out=paired_summary(rows,{'opus':{'a':'RULE','b':'OTHER'},'haiku':{'a':'NONE','b':'OTHER'}})
        self.assertEqual(out['n'],3)
        self.assertEqual(out['opus_rule_haiku_not_rule'],2)
        self.assertEqual(out['agreement'],1/3)
        self.assertEqual(out['by_checkpoint']['c']['n'],2)

    def test_invalid_pairs_never_count_as_agreement(self):
        out=paired_summary([dict(text='x',checkpoint='c')],{'opus':{'x':'INVALID'},'haiku':{'x':'INVALID'}})
        self.assertEqual(out['agreement'],0)
        self.assertEqual(out['binary_agreement'],0)
        self.assertEqual(out['valid_pairs'],0)

if __name__=='__main__':unittest.main()
