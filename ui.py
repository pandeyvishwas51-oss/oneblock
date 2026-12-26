"""oneblock UI: python ui.py MODEL_FOLDER [PORT]   then type a prompt in the page that opens. Runs only on this computer (127.0.0.1)."""
import inspect,io,json,sys,threading,time,webbrowser,torch,oneblock
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
FOLDER=sys.argv[1] if len(sys.argv)>1 else sys.exit(__doc__); PORT=int(sys.argv[2]) if len(sys.argv)>2 else 7860; LOCK=threading.Lock(); PIPE=[]
PAGE="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>oneblock</title>
<style>body{font:16px system-ui;background:#0d0f12;color:#e8eaed;max-width:720px;margin:auto;padding:24px}textarea,select,input,button{font:inherit;border-radius:10px;border:1px solid #333;background:#16191e;color:inherit;padding:10px}
textarea{width:100%;box-sizing:border-box;height:90px}button{background:#7cf5c0;color:#06251a;border:0;font-weight:600;cursor:pointer}button:disabled{opacity:.5}img{width:100%;border-radius:14px;margin-top:16px}label{margin-right:12px}small{color:#9aa0a6}</style>
<h1>oneblock</h1><small>__FOLDER__</small><p><label for=p>Prompt</label><textarea id=p>A red fox in fresh snow at sunrise, photorealistic</textarea>
<p><label>Size <select id=s><option>512<option selected>768<option>1024</select></label><label>Steps <input id=n type=number value=4 min=1 max=60 style="width:70px"></label><label>Seed <input id=d type=number value=7 style="width:90px"></label><button id=b>Make picture</button>
<p id=m role=status></p><img id=i alt="">
<script>b.onclick=async()=>{b.disabled=true;m.textContent='Working. The first picture is the slowest.';try{let r=await fetch('/make',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p.value,size:+s.value,steps:+n.value,seed:+d.value})});
if(!r.ok)throw new Error(await r.text());i.src=URL.createObjectURL(await r.blob());i.alt=p.value;m.textContent='Done in '+r.headers.get('X-Seconds')+' s'}catch(e){m.textContent='Failed: '+e.message}b.disabled=false}</script>"""
def make(prompt,size,steps,seed):
    with LOCK:                                   # one picture at a time
        if not PIPE: PIPE.append(oneblock.pipeline(FOLDER))
        k=dict(prompt=prompt,height=size,width=size,num_inference_steps=steps,guidance_scale=1.0,generator=torch.Generator('cpu').manual_seed(seed))
        ok=inspect.signature(PIPE[0].__call__).parameters; out=io.BytesIO(); PIPE[0](**{a:b for a,b in k.items() if a in ok}).images[0].save(out,'PNG'); return out.getvalue()
class H(BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def send(s,code,kind,body,**h):
        s.send_response(code); s.send_header('Content-Type',kind); s.send_header('Content-Length',str(len(body))); [s.send_header(a.replace('_','-'),b) for a,b in h.items()]; s.end_headers(); s.wfile.write(body)
    def do_GET(s): s.send(200,'text/html',PAGE.replace('__FOLDER__',FOLDER.replace('<','')).encode()) if s.path=='/' else s.send(404,'text/plain',b'not found')
    def do_POST(s):
        try:
            me=(f'127.0.0.1:{PORT}',f'localhost:{PORT}')      # other websites cannot call this: right host, our own page as origin, and a JSON body (which a cross-site form cannot send)
            if s.path!='/make' or s.headers.get('Host') not in me or s.headers.get('Origin','').removeprefix('http://') not in me or s.headers.get('Content-Type')!='application/json': return s.send(403,'text/plain',b'not allowed')
            j=json.loads(s.rfile.read(min(int(s.headers.get('Content-Length',0)),20000))); t=time.time()
            png=make(str(j['prompt'])[:2000],min(max(int(j['size'])//16*16,256),1536),min(max(int(j['steps']),1),60),int(j['seed'])); s.send(200,'image/png',png,X_Seconds=f'{time.time()-t:.0f}')
        except Exception as e: s.send(500,'text/plain',str(e)[:300].encode())
if __name__=='__main__':
    print(f'oneblock UI: http://127.0.0.1:{PORT}   (Ctrl+C to stop)'); threading.Timer(1,webbrowser.open,[f'http://127.0.0.1:{PORT}']).start(); ThreadingHTTPServer(('127.0.0.1',PORT),H).serve_forever()
