"""Local smoke tests. No writes to the live patient database."""
import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from PIL import Image
from fastapi import HTTPException, UploadFile
import api
import inference
import mri_validator as validator

ROOT = Path(__file__).resolve().parent
SAMPLE = next((ROOT.parent/'demo_mri/OAS1_0034').glob('*_100.jpg'))
BLANK = inference.png(Image.new('L', (224,224), 100))


def submit(*payloads):
    files = [UploadFile(file=io.BytesIO(data)) for data in payloads]
    return api.study(patient=1, sample=-1, net=0, model='attn_mil', fold=0,
                     files=files, u={'id':1,'name':'Test'})


class Screening(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {'id': 12}
        mock = patch.object(api, 'db', self.db)
        mock.start()
        self.addCleanup(mock.stop)

    def test_reject_before_analysis_and_write(self):
        with patch.object(inference, 'analyze') as model:
            for data, status in [(b'invalid',400), (BLANK,422), ((ROOT/'public/logo.png').read_bytes(),400),
                                 (next((ROOT/'local-artifacts/mri-data/photos').iterdir()).read_bytes(),422)]:
                self.db.reset_mock()
                with self.assertRaises(HTTPException) as caught:
                    submit(SAMPLE.read_bytes(), data)
                self.assertEqual(caught.exception.status_code,status)
                if status==422:
                    self.assertIn('số 2', caught.exception.detail)
                self.assertEqual(self.db.call_count,1)
            model.assert_not_called()

    def test_missing_weights_block_analysis(self):
        with patch.object(validator,'load_validator',side_effect=FileNotFoundError), \
                patch.object(inference,'analyze') as model, self.assertLogs(level='ERROR'):
            with self.assertRaises(HTTPException) as caught:
                submit(SAMPLE.read_bytes())
            self.assertEqual(caught.exception.status_code,503)
            model.assert_not_called()

    def test_demo(self):
        for folder in sorted((ROOT.parent/'demo_mri').glob('OAS1_*')):
            data = [p.read_bytes() for p in sorted(folder.glob('*.jpg'))]
            result = validator.validate(data)
            self.assertEqual(result['count'],len(data))

    def test_end_to_end_with_mock_database(self):
        self.assertEqual(submit(SAMPLE.read_bytes()),12)
        conn = self.db.return_value.__enter__.return_value
        insert = next(call for call in conn.execute.call_args_list if 'insert into studies' in call.args[0])
        result = insert.args[1][-1].obj
        self.assertEqual(result['screening']['count'],1)
        self.assertIn('score',result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
