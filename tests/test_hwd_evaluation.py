import json
from pathlib import Path
import tempfile
import unittest
from xml.sax.saxutils import escape
import zipfile

import numpy as np
from scripts.evaluate_hwd import read_ecg, summarize


class ReferenceExportTests(unittest.TestCase):
    def test_reads_numeric_json_from_docx(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ecg.docx'
            payload = escape(json.dumps({'code': 0, 'ecgData': '1,2,3,4,'}))
            xml = f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{payload}</w:t></w:r></w:p></w:body></w:document>'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('word/document.xml', xml)
            np.testing.assert_array_equal(read_ecg(path), [1, 2, 3, 4])

    def test_summary_does_not_treat_missing_hr_as_zero_error(self):
        rows = [{'model_hr_error_bpm': None, 'ppg_hr_error_bpm': 2.,
                 'ecg_pearson_r': .2, 'ecg_zscore_rmse': 1.},
                {'model_hr_error_bpm': -4., 'ppg_hr_error_bpm': -2.,
                 'ecg_pearson_r': .4, 'ecg_zscore_rmse': 1.}]
        metrics = summarize(rows)
        self.assertEqual(metrics['n_records'], 2)
        self.assertEqual(metrics['model_hr']['n'], 1)
        self.assertEqual(metrics['model_hr']['mae_bpm'], 4.)
        self.assertEqual(summarize([])['model_hr']['mae_bpm'], None)


if __name__ == '__main__':
    unittest.main()
