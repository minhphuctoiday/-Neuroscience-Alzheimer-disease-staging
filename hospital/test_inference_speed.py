"""Regression tests with existing local weights. No DB or network calls."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import inference
import mri_validator as mv



class InferenceRegression(unittest.TestCase):
    def test_cams_all_ordinal_classes(self):
        import torch
        from pipeline.explainability.gradcam_mil import bag_cams

        net,_=inference.load('attn_mil',0)
        images=torch.randn(5,3,96,96,generator=torch.Generator().manual_seed(42))
        for target in range(3):
            expected=bag_cams(net,images,target_class=target,chunk_size=2)
            with patch.object(net.encoder.trunk,'forward',wraps=net.encoder.trunk.forward) as trunk:
                actual=bag_cams(net,images,target_class=target,chunk_size=2,return_details=False)
                self.assertEqual(trunk.call_count,3)
            self.assertEqual(actual['class'],target)
            self.assertNotIn('grad',actual)
            self.assertNotIn('activations',actual)
            for key in ('probs','attention'):
                np.testing.assert_array_equal(expected[key],actual[key])
            for name in ('Grad-CAM','Grad-CAM++'):
                np.testing.assert_array_equal(expected['maps'][name],actual['maps'][name])

    def test_cuda_fallback(self):
        import torch
        for error in [torch.cuda.OutOfMemoryError('oom'), RuntimeError('CUDA error')]:
            with patch.object(torch.cuda,'is_available',return_value=True), patch.object(torch.cuda,'get_device_name',return_value='test'), patch.object(inference,'_run',side_effect=[error,({'device':'cpu'},[])]) as run:
                result,_=inference.analyze([], 'mean_mil',0,gray=[],mode='auto')
                self.assertEqual([c.args[-1] for c in run.call_args_list],['cuda','cpu'])
                self.assertEqual(result['device'],'cpu')

    def test_cpu_without_gpu(self):
        import torch
        with patch.object(torch.cuda,'is_available',return_value=False), patch.object(inference,'_run',return_value=({},[])) as run:
            inference.analyze([], 'mean_mil',0,gray=[],mode='auto')
            self.assertEqual(run.call_args.args[-1],'cpu')
