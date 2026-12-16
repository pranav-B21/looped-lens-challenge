import io
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save

from visual_eval import lenses


class CandidateTests(unittest.TestCase):
    def test_wrong_checkpoint_fails_integrity_check(self):
        with patch("urllib.request.urlopen",return_value=io.BytesIO(b"wrong")):
            with self.assertRaisesRegex(ValueError,"digest"):
                lenses.fetch("unused","unused")

    def test_transient_network_failure_retries(self):
        import hashlib
        blob = save({"A":torch.zeros(2)})
        with patch.object(lenses,"DIGEST",hashlib.sha256(blob).hexdigest()), patch("time.sleep"), \
                patch("urllib.request.urlopen",side_effect=[TimeoutError(),io.BytesIO(blob)]) as get:
            result = lenses.fetch("unused","unused")
            self.assertEqual(get.call_count,2)
            self.assertEqual(result["A"].shape,(2,))

    def test_other_visits_do_not_fetch(self):
        with patch.object(lenses,"fetch",side_effect=AssertionError), \
                patch.object(lenses,"logit_lens",return_value=torch.arange(10)) as plain:
            h = torch.ones(2304,dtype=torch.bfloat16)
            blocks = torch.zeros(4,2304)
            lenses.shared_lens(None,h,blocks,45)
            plain.assert_called_once_with(None,h,blocks,45)
