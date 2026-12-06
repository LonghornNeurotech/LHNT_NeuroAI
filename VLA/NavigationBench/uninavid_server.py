"""Optional wrapper deployed ON the supplied cloud GPU, inside Uni-NaVid's env.

Uses the upstream Python agent. This project defines /act; upstream has no assumed
REST contract. GPU/checkpoint integration has not been exercised in this package.
"""
import argparse
import base64
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import re


def infer(agent, request):
    import cv2
    import numpy as np
    frames = request['frames']
    if not 1 <= len(frames) <= 16 or not isinstance(request['goal'], str):
        raise ValueError('Invalid packet')
    times = [f['time_s'] for f in frames]
    if times != sorted(times):
        raise ValueError('Frames out of order')
    rgb = []
    for f in frames:
        prefix, data = f['image_url'].split(',', 1)
        if prefix != 'data:image/jpeg;base64':
            raise ValueError('Only inline JPEG observations accepted')
        image = cv2.imdecode(np.frombuffer(base64.b64decode(data, validate=True),
                                           dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Invalid image')
        rgb.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # Independent bounded contexts: no stale cache from a different scenario/run.
    agent.reset(task_type='vln')
    agent.rgb_list = rgb
    text = agent.predict_inference(agent.promt_template.format(request['goal']))
    actions = re.findall(r'\b(?:forward|left|right|stop)\b', text.lower())
    remaining = re.sub(r'\b(?:forward|left|right|stop)\b', '', text.lower())
    if not 1 <= len(actions) <= 4 or re.search(r'[a-z0-9]', remaining):
        raise ValueError('Unexpected native action output')
    return dict(actions=actions, native_text=text,
                context_mode='reset_per_bounded_context', usage=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8088)
    args = p.parse_args()
    # Add the upstream checkout to PYTHONPATH and install its dependencies first.
    from offline_eval_uninavid import UniNaVid_Agent
    agent = UniNaVid_Agent(args.checkpoint)
    token = os.environ['UNINAVID_API_KEY']

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != '/act':
                self.send_error(404); return
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token):
                self.send_error(401); return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 16_000_000:
                    self.send_error(413); return
                data = json.loads(self.rfile.read(length))
                result = infer(agent, data)
                encoded = json.dumps(result).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers(); self.wfile.write(encoded)
            except Exception:
                self.send_error(422, 'Inference failed')

    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
