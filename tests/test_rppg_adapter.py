import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from utils.rppg_adapter import normalize_rppg, DEFAULT_PROFILE


class AmplitudeAdapterTests(unittest.TestCase):
    def setUp(self):
        t=np.arange(512)/51.2
        self.x=np.sin(2*np.pi*1.3*t)+.2*np.sin(2*np.pi*2.6*t)
        self.profile=json.loads(DEFAULT_PROFILE.read_text())

    def test_quantile_mapping_and_samplewise_affinity(self):
        y=normalize_rppg(self.x,'reference_quantile')
        np.testing.assert_allclose(np.quantile(y,[.01,.99]),
            [self.profile['target_q01'],self.profile['target_q99']],atol=1e-12)
        self.assertGreater(np.corrcoef(self.x,y)[0,1],1-1e-12)
        # Positive affine scaling must preserve locations of every slope sign.
        np.testing.assert_array_equal(np.diff(self.x)>0,np.diff(y)>0)
        self.assertEqual(np.argmax(self.x),np.argmax(y))

    def test_input_gain_and_offset_do_not_change_adapted_result(self):
        np.testing.assert_allclose(normalize_rppg(self.x,'reference_quantile'),
            normalize_rppg(self.x*33+50,'reference_quantile'),atol=1e-12)

    def test_legacy_is_exact(self):
        np.testing.assert_array_equal(normalize_rppg(self.x,'minmax'),
            (self.x-self.x.min())/np.ptp(self.x))

    def test_invalid_signals_fail(self):
        for x in (np.ones(512),np.array([0,np.nan,1]),np.ones((2,512))):
            with self.assertRaises(ValueError):normalize_rppg(x,'reference_quantile')

    def test_invalid_profile_cannot_invert_polarity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'profile.json'
            p.write_text(json.dumps({**self.profile,'target_q99':self.profile['target_q01']-1}))
            with self.assertRaises(ValueError):normalize_rppg(self.x,'reference_quantile',p)


if __name__=='__main__':unittest.main()
