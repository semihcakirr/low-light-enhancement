"""Local, browser-based demonstration. All processing runs on the local server."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser
import cv2
import numpy as np
from enhance import enhance, metrics, paired_images, read_image, params_checked

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
MAX_REQUEST = 40*1024*1024


def pairs():
    result = {}
    for split in ['demo','eval15','our485']:
        try:
            for name, low, high in paired_images(DATA,split):
                result[f'{split}/{name}'] = (low, high)
        except ValueError:
            pass
    return result


def encode(img):
    ok, data = cv2.imencode('.png', cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
    if not ok: raise ValueError('PNG encoding failed')
    return 'data:image/png;base64,'+base64.b64encode(data).decode('ascii')


def decode(s):
    data=base64.b64decode(s.split(',',1)[-1],validate=True)
    img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if img is None: raise ValueError('Unreadable image; choose PNG or JPEG.')
    if img.shape[0]*img.shape[1]>5_000_000: raise ValueError('Image too large (maximum 5 megapixels).')
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)


def process(body):
    if body.get('pair'):
        pair= pairs().get(body['pair'])
        if pair is None: raise ValueError('Pair not found. Download the dataset or refresh the page.')
        low, ref = map(read_image,pair)
        source=body['pair']
    else:
        low=decode(body['low']); ref=decode(body['high']) if body.get('high') else None
        source='Uploaded images'
    if ref is not None and low.shape!=ref.shape: raise ValueError('Low and reference dimensions must match exactly.')
    p=params_checked(body.get('params'))
    imgs=enhance(low,p)
    results=[]
    for name,img in imgs.items():
        scores=metrics(ref,img) if ref is not None else None
        if scores and not np.isfinite(scores['psnr']): scores['psnr']='∞'
        results.append({'name':name,'image':encode(img),'metrics':scores})
    return {'source':source,'size':list(low.shape[:2]),'reference':encode(ref) if ref is not None else None,'results':results,'parameters':p}


class Handler(BaseHTTPRequestHandler):
    def respond(self,status,body,ctype):
        self.send_response(status); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def json(self,status,data): self.respond(status,json.dumps(data,allow_nan=False).encode(),'application/json; charset=utf-8')
    def do_GET(self):
        if self.path=='/': self.respond(200,(BASE/'static/index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/api/pairs': self.json(200,{'pairs':list(pairs())})
        else: self.respond(404,b'Not found','text/plain')
    def do_POST(self):
        if self.path!='/api/enhance': self.respond(404,b'Not found','text/plain'); return
        try:
            n=int(self.headers.get('Content-Length',0))
            if n<=0 or n>MAX_REQUEST: raise ValueError('Invalid request size')
            self.json(200,process(json.loads(self.rfile.read(n))))
        except (ValueError,KeyError,TypeError, OSError, cv2.error) as e: self.json(400,{'error':str(e)})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--port',type=int,default=8765); parser.add_argument('--no-browser',action='store_true'); a=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    url=f'http://127.0.0.1:{a.port}'; print(f'LowLight Lab: {url}\nPress Ctrl+C to stop.',flush=True)
    if not a.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
