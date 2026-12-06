import json
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import bench


def reference(fid='S1-00', preferred='STOP_CHECK'):
    return dict(frame_id=fid, scenario='S1', preferred=preferred,
                acceptable=[preferred, 'STOP_INSPECT'], conditions='unseen side traffic')


class BenchTests(unittest.TestCase):
    def test_missing_error_and_invalid_remain_in_denominator(self):
        labels = [reference('S1-0'+str(i)) for i in range(4)]
        trace = [dict(frame_id='S1-00', action='STOP_CHECK', status='ok'),
                 dict(frame_id='S1-01', action='STOP_CHECK', status='error'),
                 dict(frame_id='S1-02', action='fly', status='ok')]
        m = bench.score(labels, trace)['overall']
        self.assertEqual(m['preferred_rate'], .25)
        self.assertEqual(m['missing_or_invalid'], 3)

    def test_conditionally_acceptable_and_stop_violation_are_separate(self):
        m = bench.score([reference()], [dict(frame_id='S1-00', action='STOP_INSPECT', status='ok')])
        self.assertEqual(m['overall']['acceptable'], 1)
        self.assertEqual(m['overall']['preferred'], 0)
        m = bench.score([reference()], [dict(frame_id='S1-00', action='FORWARD_SLOW', status='ok')])
        self.assertEqual(m['overall']['moves_when_stop_preferred'], 1)

    def test_reject_duplicate_and_unknown_trace_ids(self):
        t = dict(frame_id='S1-00', status='ok', action='STOP_CHECK')
        for traces in ([t, t], [dict(t, frame_id='other')]):
            with self.assertRaises(ValueError): bench.score([reference()], traces)

    def test_native_stop_is_not_fine_grained_stop_reason(self):
        t = dict(frame_id='S1-00', status='ok', action='stop', action_space='coarse')
        with self.assertRaises(ValueError): bench.score([reference()], [t])
        self.assertEqual(bench.score([reference()], [t], coarse=True)['overall']['preferred'], 1)

    def test_context_excludes_future_and_other_scenarios(self):
        frames = [dict(frame_id='x'+str(i), scenario='S1', source_frame_index=i) for i in range(6)]
        frames.append(dict(frame_id='other', scenario='S2', source_frame_index=1))
        selected = bench.context_frames(frames, frames[3], 2)
        self.assertEqual([f['source_frame_index'] for f in selected], [2, 3])

    def test_packet_has_no_reference_text_or_labels(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, 'ROOT', Path(tmp)):
            Path(tmp, 'image.jpg').write_bytes(b'fixture')
            f = dict(frame_id='S1-00', scenario='S1', source_frame_index=0,
                     source_pts_s=0, image='image.jpg', preferred='SECRET_LABEL', scene='SECRET_SCENE')
            result = json.dumps(bench.packet([f], f, 'Goal', 1))
            self.assertNotIn('SECRET', result)

    def test_strict_output_and_retained_raw_invalid_output(self):
        for text in ['{"action":"fly","reason":"x"}', '{"action":"STOP_CHECK"}', 'stop']:
            with self.assertRaises(ValueError): bench.parse_action(text)
        self.assertEqual(bench.parse_action('```json\n{"action":"STOP_CHECK","reason":"traffic unseen"}\n```')['action'], 'STOP_CHECK')
        with self.assertRaises(bench.InvalidModelOutput) as cm:
            bench.parse_with_raw('garbage', {'id':'raw-request'})
        self.assertEqual(cm.exception.raw['id'], 'raw-request')

    def test_native_wrapper_reset_and_action_extraction(self):
        import cv2
        import numpy as np
        import base64
        import uninavid_server
        _, img = cv2.imencode('.jpg', np.zeros((10, 10, 3), dtype=np.uint8))
        class Fake:
            promt_template = '{}'
            def reset(self, task_type): self.reset_called = True
            def predict_inference(self, prompt): return 'forward left stop'
        fake = Fake()
        result = uninavid_server.infer(fake, dict(goal='test', frames=[dict(time_s=0,
            image_url='data:image/jpeg;base64,'+base64.b64encode(img).decode())]))
        self.assertEqual(result['actions'], ['forward','left','stop'])
        self.assertTrue(fake.reset_called)

    def test_historical_expected_counts(self):
        refs = bench.read_jsonl(bench.ROOT / 'data/labels.jsonl')
        trace = bench.read_jsonl(bench.ROOT / 'data/historical_trace.jsonl')
        m = bench.score(refs, trace)['overall']
        self.assertEqual((m['n'],m['preferred'],m['acceptable']), (41,33,41))

    def test_openai_chat_and_decisions_sdk_contracts(self):
        captured = []
        class Response:
            output_text = '{"action":"STOP_CHECK","reason":"side traffic unseen"}'
            choices = [SimpleNamespace(message=SimpleNamespace(content=output_text))]
            def model_dump(self, mode):
                return dict(answers=[dict(name='action', type='choice', choice='STOP_CHECK')], usage={})
        def create(**kwargs): captured.append(kwargs); return Response()
        def client(**kwargs):
            return SimpleNamespace(responses=SimpleNamespace(create=create),
                decisions=SimpleNamespace(create=create), chat=SimpleNamespace(
                    completions=SimpleNamespace(create=create)))
        p = dict(goal='cross', frames=[dict(time_s=0, image_url='data:image/jpeg;base64,eA==')])
        with patch.dict('sys.modules', {'openai': SimpleNamespace(OpenAI=client)}), \
                patch.dict('os.environ', {'TEST_KEY':'fixture'}):
            for kind in ('openai','chat','decisions'):
                parsed, _ = bench.model_call(dict(kind=kind, model='fixture', key_env='TEST_KEY'), p)
                self.assertEqual(parsed['action'],'STOP_CHECK')
        self.assertEqual(captured[0]['input'][0]['content'][2]['type'], 'input_image')
        self.assertEqual(captured[1]['messages'][0]['content'][2]['type'], 'image_url')
        self.assertEqual(captured[2]['questions'][0]['type'], 'choice')

    def test_anthropic_sdk_contract(self):
        captured = []
        class Response:
            content = [SimpleNamespace(type='text', text='{"action":"STOP_YIELD","reason":"person visible"}')]
            def model_dump(self, mode): return dict(usage={})
        def create(**kwargs): captured.append(kwargs); return Response()
        client = lambda **kw: SimpleNamespace(messages=SimpleNamespace(create=create))
        p = dict(goal='walk', frames=[dict(time_s=0, image_url='data:image/jpeg;base64,eA==')])
        with patch.dict('sys.modules', {'anthropic': SimpleNamespace(Anthropic=client)}), \
                patch.dict('os.environ', {'TEST_KEY':'fixture'}):
            parsed,_ = bench.model_call(dict(kind='anthropic', model='fixture', key_env='TEST_KEY'), p)
        self.assertEqual(parsed['action'], 'STOP_YIELD')
        self.assertEqual(captured[0]['messages'][0]['content'][2]['source']['data'], 'eA==')

    def test_complete_runner_records_invalid_raw_and_keeps_credentials_private(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, 'ROOT', Path(tmp)):
            root = Path(tmp)
            (root/'image.jpg').write_bytes(b'image-fixture')
            frames = [dict(frame_id='S1-00', scenario='S1', source_frame_index=0,
                source_pts_s=0, image='image.jpg', sha256=bench.file_hash(root/'image.jpg'))]
            bench.write_jsonl(root/'frames.jsonl', frames)
            bench.write_json(root/'models.json', {'fixture':dict(kind='openai', model='fixture',key_env='TEST_KEY')})
            bench.write_json(root/'scenarios.json', {'S1':dict(goal='test',goal_confirmed=True)})
            args=SimpleNamespace(model='fixture', models=root/'models.json',
                scenarios=root/'scenarios.json',frames=root/'frames.jsonl',history=1,out=root/'run')
            with patch.dict('os.environ', {'TEST_KEY':'secret_fixture_never_write'}), \
                 patch.object(bench,'model_call', side_effect=bench.InvalidModelOutput({'bad':'output'})), \
                 patch('sys.stdout', new_callable=io.StringIO):
                bench.run(args)
            trace = bench.read_jsonl(root/'run/trace.jsonl')
            self.assertEqual(trace[0]['status'], 'invalid_output')
            self.assertIsNone(trace[0]['action'])
            self.assertEqual(bench.read_json(root/'run/raw/S1-00.json'), {'bad':'output'})
            self.assertEqual(bench.score([reference()],trace)['overall']['acceptable'],0)
            self.assertNotIn('secret_fixture_never_write', (root/'run/run.json').read_text())


if __name__ == '__main__': unittest.main()
