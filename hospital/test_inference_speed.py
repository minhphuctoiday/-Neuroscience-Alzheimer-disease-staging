"""Regression tests with existing local weights. No DB or network calls."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import inference
import mri_validator as mv
import stage4


class InferenceRegression(unittest.TestCase):
    def test_cams_on_both_sides_and_at_threshold(self):
        import torch
        from pipeline.explainability.gradcam_mil import bag_cams

        net,_,_=inference.load('attn_mil',0)
        images=torch.randn(5,3,96,96,generator=torch.Generator().manual_seed(42))
        for target in (0,1):
            expected=bag_cams(net,images,target_class=target,chunk_size=2)
            score=float(expected['probs'][1])
            threshold=score if target==1 else score+1e-6
            with patch.object(net.encoder.trunk,'forward',wraps=net.encoder.trunk.forward) as trunk:
                actual=bag_cams(net,images,decision_threshold=threshold,chunk_size=2,return_details=False)
                self.assertEqual(trunk.call_count,3)
            self.assertEqual(actual['class'],target)
            self.assertNotIn('grad',actual)
            self.assertNotIn('activations',actual)
            for key in ('probs','attention'):
                np.testing.assert_array_equal(expected[key],actual[key])
            for name in ('Grad-CAM','Grad-CAM++'):
                np.testing.assert_array_equal(expected['maps'][name],actual['maps'][name])

    def test_reuse_features_for_four_levels(self):
        sample=next((inference.ROOT/'demo_mri/OAS1_0034').glob('*_100.jpg'))
        raw=[sample.read_bytes()]
        expected=stage4.predict(raw)
        with patch.object(mv,'embed',wraps=mv.embed) as embed:
            _,gray,features=mv.validate(raw,return_inputs=True)
            actual=stage4.predict(raw,features=features)
            self.assertEqual(embed.call_count,1)
        self.assertEqual(actual,expected)
        with Image.open(sample) as image:
            np.testing.assert_array_equal(gray[0],np.asarray(image.convert('L')))


if __name__=='__main__':
    unittest.main()
