"""oneblock: take a big open model of any kind, make it small on disk, and run it in the memory of one block.

  python oneblock.py look REPO_OR_FOLDER             what is inside, and what it would need. Downloads only the file lists, never the weights
  python oneblock.py squeeze REPO_OR_FOLDER OUT      compress to 4-bit. From Hugging Face it compresses while downloading, so the full-size files never touch your disk
  python oneblock.py check                           self-test on four different kinds of model
  python ui.py MODEL_FOLDER                          a page in your browser: type a prompt, get a picture

Picture and video models (diffusers), every part streamed:
  pipe = oneblock.pipeline('MODEL_FOLDER'); pipe(prompt='a red fox').images[0]

In Python, for any PyTorch model:
  with oneblock.empty(): model = TheModel(config)    builds the model without using memory for weights
  oneblock.stream(model, 'OUT', device='mps')        then use the model as usual ('cuda' and 'cpu' are the same code)

How: big models repeat one block many times. The blocks are found by name and stay compressed on the SSD. While one block runs, a reader thread fetches the next one.
On a Mac the bytes go from the SSD straight into GPU memory, and 4-bit weights are expanded there in one step.
Only safetensors files are read, because the older .bin/.pt files can run code hidden inside them."""
import contextlib,ctypes,json,math,os,re,shutil,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from torch import nn
G=32      # weights that share one scale
BEND=1.2  # the 16 levels of a group sit closer together in the middle of its range, where most weights are (a sinh curve)
LEVEL=[.5+.5*math.sinh(BEND*(i/7.5-1))/math.sinh(BEND) for i in range(16)]
T={'F64':torch.float64,'F32':torch.float32,'F16':torch.float16,'BF16':torch.bfloat16,'I64':torch.int64,'I32':torch.int32,'I16':torch.int16,'I8':torch.int8,'U8':torch.uint8,'BOOL':torch.bool}
NAME={v:k for k,v in T.items()}; HF='https://huggingface.co/'

def _web(url,a=None,b=None):
    q=urllib.request.Request(url,headers={'User-Agent':'oneblock',**({'Range':f'bytes={a}-{b-1}'} if b else {})})
    for i in range(4):
        try:
            with urllib.request.urlopen(q,timeout=60) as r: d=r.read()
            if b and len(d)>b-a: raise OSError('the server ignored the range')
            return d
        except OSError as e:
            if i==3 or getattr(e,'code',0) in (401,403,404): raise
            time.sleep(2**i)

class Store:
    """All tensors of a model, on disk or on Hugging Face. Reading one tensor reads only its bytes."""
    def __init__(s,where,part=''):
        s.where=str(where); s.web=not Path(where).exists(); s.t={}; s.licence=''
        if s.web:
            assert re.fullmatch(r'[\w.-]+/[\w.-]+',s.where),f'no such folder, and not a Hugging Face name: {where}'
            i=json.loads(_web(HF+'api/models/'+s.where)); s.licence=(i.get('cardData') or {}).get('license_name') or (i.get('cardData') or {}).get('license') or 'not stated'
            s.rev=i['sha']; s.all=[(f['path'],f.get('size',0)) for f in json.loads(_web(f'{HF}api/models/{s.where}/tree/{s.rev}?recursive=1')) if f['type']=='file']
        else: r=Path(where); s.all=[(str(p.relative_to(r)),p.stat().st_size) for p in sorted(r.rglob('*')) if p.is_file()]
        s.files=[f for f,_ in s.all if f.endswith('.safetensors') and f.startswith(part)]
        if not s.files: sys.exit(f'{where}: no safetensors files'+(' (only .bin/.pt, which can hide code)' if any(f.endswith(('.bin','.pt','.pth','.ckpt')) for f,_ in s.all) else ''))
        size=dict(s.all)
        with ThreadPoolExecutor(8) as x:
            for f,(n,h) in zip(s.files,x.map(s._head,s.files)):
                for k,v in h.items():
                    if k=='__metadata__': continue
                    d,sh,(a,b)=v['dtype'],tuple(v['shape']),v['data_offsets']      # a model file is not trusted: every tensor must lie inside its file and be as long as its shape says
                    if d not in T or not all(type(i) is int and i>=0 for i in (*sh,a,b)) or b-a!=math.prod(sh)*T[d].itemsize or 8+n+b>size[f]: raise ValueError(f'{f}: tensor {k} is damaged')
                    s.t[(f,k)]=(d,sh,8+n+a,b-a)
    def _open(s,f): return open(Path(s.where)/f,'rb',buffering=0)
    def _bytes(s,f,a,b,o=None):
        """Bytes a to b of one file, into o if given."""
        o=memoryview(bytearray(b-a) if o is None else o)
        if s.web: o[:]=_web(f'{HF}{s.where}/resolve/{s.rev}/{f}',a,b); return o
        with s._open(f) as h:
            h.seek(a); n=0
            while n<len(o):
                z=h.readinto(o[n:n+(64<<20)]); assert z,f'{f} is cut short'; n+=z
        return o
    def _head(s,f):
        n=int.from_bytes(s._bytes(f,0,8),'little'); assert n<200e6,f'{f} is damaged'; return n,json.loads(bytes(s._bytes(f,8,8+n)))
    def room(s,key,dev):
        """Empty GPU memory that read() can fill straight from the SSD, or None where that cannot work. An Apple chip shares memory between GPU and CPU, so no copy is needed in between."""
        d,_,a,n=s.t[key]; pad=a&16383; size=T[d].itemsize
        if n and d!='F64' and pad%size==0: return torch.empty((pad+n)//size,dtype=T[d],device=dev)
    def read(s,key,room=None):
        """One tensor. Reading starts on a page edge of the file and of memory, so an SSD can deliver without a stop in the file cache."""
        d,shape,a,n=s.t[key]; pad=a&16383
        if room is not None: s._bytes(key[0],a-pad,a+n,_cpu_side(room)); return room[pad//T[d].itemsize:].reshape(shape)
        return torch.frombuffer(s._bytes(key[0],a-pad,a+n),dtype=T[d],count=math.prod(shape),offset=pad).reshape(shape) if n else torch.empty(shape,dtype=T[d])
def _cpu_side(t):
    """The memory of an Apple GPU tensor, as the CPU sees it.
    ponytail: leans on torch keeping a Metal buffer behind data_ptr() (true up to torch 2.16). `check` compares results exactly, so it fails loudly if that ever changes."""
    o=ctypes.CDLL('/usr/lib/libobjc.dylib'); o.objc_msgSend.restype=o.sel_registerName.restype=ctypes.c_void_p; o.objc_msgSend.argtypes=[ctypes.c_void_p]*2
    return (ctypes.c_char*t.nbytes).from_address(o.objc_msgSend(t.data_ptr(),o.sel_registerName(b'contents')))

def spot(name):
    """'enc.layers.7.attn.weight' -> ('enc.layers', 7). The first number in a name is the block number."""
    m=re.match(r'(.*?)\.(\d+)\.',name); return (m[1],int(m[2])) if m else None
def blocks(names):
    """Block lists: the same name with different numbers, holding the same kind of weights at least twice."""
    g={}
    for n in names:
        if (q:=spot(n)): g.setdefault(q[0],{}).setdefault(q[1],[]).append(n)
    return {k:v for k,v in g.items() if len(v)>1}

def pack(w):
    """4 bits a weight. Every group of 32 also keeps two bytes: where its range starts and how wide it is, counted in 255ths of the range of its whole row."""
    x=w.float().reshape(w.shape[0],-1,G); r0=x.amin((1,2),keepdim=True); R=(x.amax((1,2),keepdim=True)-r0).clamp_min(1e-30)/255
    a=((x.amin(-1,keepdim=True)-r0)/R).floor().clamp_(0,255); lo=r0+a*R; b=((x.amax(-1,keepdim=True)-lo)/R).ceil().clamp_(1,255); L=torch.tensor(LEVEL,device=w.device)
    q=torch.bucketize((x-lo)/(b*R),(L[1:]+L[:-1])/2).to(torch.uint8).reshape(w.shape); return q[:,::2]|(q[:,1::2]<<4),torch.cat((a,b),-1).to(torch.uint8),torch.cat((r0,R),-1).squeeze(1)
_metal={}
def unpack(q,fit,row,dtype):
    if not (q.dtype==fit.dtype==torch.uint8 and row.dtype==torch.float32 and q.ndim==2 and q.shape[1]*2%G==0 and fit.shape==(q.shape[0],q.shape[1]*2//G,2) and row.shape==(q.shape[0],2)): raise ValueError('damaged 4-bit weights')      # the GPU kernel trusts these sizes
    if q.device.type=='mps' and dtype in (torch.float16,torch.float32):      # one pass on the GPU, no temporary copies
        if dtype not in _metal: _metal[dtype]=torch.mps.compile_shader('kernel void unpack(device %s* out,constant uchar* q,constant uchar* fit,constant float* row,constant long& cols,uint i [[thread_position_in_grid]]){const float L[16]={%s}; uint g=i/%d,r=i/uint(cols); out[i]=row[2*r]+row[2*r+1]*(fit[2*g]+fit[2*g+1]*L[(q[i>>1]>>((i&1)*4))&15]);}'%('half' if dtype==torch.float16 else 'float',','.join(map(str,LEVEL)),G))
        out=torch.empty(q.shape[0],q.shape[1]*2,dtype=dtype,device=q.device); _metal[dtype].unpack(out,q,fit,row,out.shape[1]); return out
    k=torch.stack((q&15,q>>4),-1).reshape(q.shape[0],-1,G).to(dtype); R=row[:,1,None,None]; wide=fit[...,1:]*R/2
    return (torch.sinh(k*(BEND/7.5)-BEND)*(wide/math.sinh(BEND)).to(dtype)+(row[:,0,None,None]+fit[...,:1]*R+wide).to(dtype)).reshape(q.shape[0],-1)
small=lambda name,d,shape:name.endswith('.weight') and spot(name) and len(shape)==2 and shape[1]%G==0 and shape[0]>=G and d in ('F32','F16','BF16','F64')

def squeeze(src,out,part='',ask=True):
    s=Store(src,part); out=Path(out); size=sum(v[3] for v in s.t.values()); need=0; plan={}
    for (f,k),(d,sh,_,n) in s.t.items():
        p=plan.setdefault(f,[])
        if small(k,d,sh): p+=[(k+'.q4','U8',(sh[0],sh[1]//2),k),(k+'.fit','U8',(sh[0],sh[1]//G,2),k),(k+'.row','F32',(sh[0],2),k)]
        else: p.append((k,d,sh,k))
    byte=lambda d,sh:torch.Size(sh).numel()*(torch.tensor([],dtype=T[d]).element_size())
    need=sum(byte(d,sh) for p in plan.values() for _,d,sh,_ in p)
    print(f'{size/1e9:.1f} GB becomes {need/1e9:.1f} GB'+(f'. Licence: {s.licence}. Read it before you use the model.' if s.web else ''))
    assert not out.exists() or not any(out.rglob('*.safetensors')),f'{out} already has a model'
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out).free<need+5e9: sys.exit('Not enough disk space.')
    if s.web and ask and input(f'Download {size/1e9:.1f} GB from huggingface.co/{src}? [y/N] ').strip().lower()!='y': sys.exit('Stopped. Nothing was downloaded.')
    t=time.time(); done=0
    for f,p in plan.items():
        h={}; at=0
        for k,d,sh,_ in p: n=byte(d,sh); h[k]={'dtype':d,'shape':sh,'data_offsets':[at,at+n]}; at+=n
        j=json.dumps(h).encode(); j+=b' '*(-len(j)%8); o=out/f; o.parent.mkdir(parents=True,exist_ok=True); tmp=o.with_suffix('.part'); last=None
        with open(tmp,'wb') as w:
            w.write(len(j).to_bytes(8,'little')+j)
            for k,d,sh,src_k in p:
                if src_k==last: continue
                last=src_k; v=s.read((f,src_k)); done+=v.nbytes
                for z in (pack(v) if k.endswith('.q4') else (v,)): w.write(z.contiguous().view(-1).view(torch.uint8).numpy().data if z.numel() else b'')
            assert w.tell()==8+len(j)+at,'size mistake'
        os.replace(tmp,o); print(f'  {f}: {done/1e9:.1f} of {size/1e9:.1f} GB, {time.time()-t:.0f} s',flush=True)
    for f,n in s.all:                                   # settings, word lists and the licence go along
        if n<50e6 and f.startswith(part) and not f.endswith('.index.json') and (f.endswith(('.json','.txt','.model','.md','.jinja')) or re.search('LICEN|NOTICE',f)): o=out/f; o.parent.mkdir(parents=True,exist_ok=True); o.write_bytes(s._bytes(f,0,n) if n else b'')
    return size/need

def look(where):
    s=Store(where); parts={}
    for (f,k),(d,sh,_,n) in s.t.items(): parts.setdefault(str(Path(f).parent) if '/' in f else Path(f).name.split('-0')[0].removesuffix('.safetensors'),{})[k]=(n,(sh[0]*sh[1]*(4+16/G)/8+8*sh[0]) if small(k,d,sh) else n)
    print(f'{where}'+(f'   licence: {s.licence}' if s.web else '')); print(f"  {'part':34}{'full GB':>9}{'4-bit GB':>10}{'blocks':>8}{'memory while streaming':>25}")
    for p,w in sorted(parts.items(),key=lambda x:-sum(v[0] for v in x[1].values())):
        B=blocks(w); inside={k for l in B.values() for b in l.values() for k in b}; big=max((sum(w[k][0] for k in b) for l in B.values() for b in l.values()),default=0); rest=sum(v[0] for k,v in w.items() if k not in inside)
        print(f'  {p[:33]:34}{sum(v[0] for v in w.values())/1e9:9.1f}{sum(v[1] for v in w.values())/1e9:10.1f}{sum(map(len,B.values())):8}{(rest+2*big)/1e9:22.2f} GB')
    print('  Memory here is for weights only. The picture or video being made needs its own memory on top.'); return parts

@contextlib.contextmanager
def empty():
    """Models built inside get no memory for weights. Small helper tables they calculate themselves stay real."""
    old=nn.Module.register_parameter
    def new(m,name,p):
        old(m,name,p)
        if p is not None: m._parameters[name]=nn.Parameter(p.detach().to('meta'),requires_grad=False)
    nn.Module.register_parameter=new
    try: yield
    finally: nn.Module.register_parameter=old

class _Block:
    def __init__(s,eng,name,mod):
        s.e,s.name,s.m,s.next,s.got,s.hold,s.reads,s.keep=eng,name,mod,None,None,None,0,False; s.keys=[n for n,_ in mod.named_parameters()]+[n for n,_ in mod.named_buffers() if f'{name}.{n}' in eng.k or f'{name}.{n}.q4' in eng.k]
    def fetch(s,rooms): return [[s.e.s.read(k,r) for k,r in x] for x in rooms]      # runs on the reader thread and only reads. Everything that gives the GPU work stays on the main thread
    def ahead(s,more):
        """Start reading this block, and `more` that run after it. Only while the GPU is idle (see _Engine.room)."""
        if s.got is None: s.got=s.e.reader.submit(s.fetch,[s.e.room(f'{s.name}.{n}') for n in s.keys])
        if s.got=='in': more+=1      # a kept block needs no reading: look one further
        if more and s.next: s.next.ahead(more-1)
    def load(s,*_):
        e=s.e
        if e.last not in (None,s): e.last.next=s      # learn the real running order. Until then the guess is the order the blocks are written in
        e.last=s
        if s.got=='in': return
        if s.got is None: e.idle(); s.ahead(1)      # nobody read it ahead: a model that changed its running order
        s.hold=s.got.result(); s.got=None; s.reads+=1      # hold: the GPU may still have to read what a weight is made from, until it has been idle once more
        for n,raw in zip(s.keys,s.hold): _put(s.m,n,e.ready(raw))
        if s.keep: e.idle(); s.hold=None; s.got='in'
    def free(s,*_):
        if s.keep: return
        s.e.idle()      # the GPU must be done with this block before its memory goes to the next one
        for n in s.keys: _put(s.m,n,None)
        s.hold=None
        if s.next: s.next.ahead(1)      # so two blocks are in memory: the next one, ready, and the one after it, being read while the next one runs
def _put(root,name,v):
    *path,n=name.split('.'); m=root
    for p in path: m=getattr(m,p)
    if n in m._parameters: m._parameters[n]=nn.Parameter(m._parameters[n].detach().to('meta') if v is None else v,requires_grad=False)
    elif v is not None: m._buffers[n]=v

class _Engine:
    def __init__(s,model,store,dev,dtype,prefix):
        s.s,s.dev,s.dtype,s.last,s.reader=store,torch.device(dev),dtype,None,ThreadPoolExecutor(1); s.k={k.removeprefix(prefix):(f,k) for f,k in store.t if k.startswith(prefix)}
        s.direct=s.dev.type=='mps' and dtype in (torch.float16,torch.float32)
    def idle(s):
        if s.dev.type=='mps': torch.mps.synchronize()
    def room(s,n):
        """Where weight n is in the files, each place with empty GPU memory to read it into (None: read into normal memory first).
        Only on the main thread while the GPU is idle: memory handed out then is surely free of work the GPU still has to do, so the reader thread may write into it."""
        if n+'.q4' not in s.k and n not in s.k: raise KeyError(f'the files have no weight called {n}')
        return [(k,s.s.room(k,s.dev) if s.direct else None) for k in ([s.k[n+e] for e in ('.q4','.fit','.row')] if n+'.q4' in s.k else [s.k[n]])]
    def ready(s,raw):
        v=raw[0]; return unpack(*(x.to(s.dev) for x in raw),s.dtype) if len(raw)==3 else v.to(s.dev,s.dtype) if v.is_floating_point() else v.to(s.dev)
    def now(s,n): s.idle(); return s.ready([s.s.read(k,r) for k,r in s.room(n)])

def stream(model,files,device='mps',dtype=torch.float16,part='',prefix='',keep_gb=0):
    """keep_gb: memory for blocks that stay loaded, which saves reading them again. prefix: text that the names in the files have in front and the model's do not."""
    e=_Engine(model,files if isinstance(files,Store) else Store(files,part),device,dtype,prefix); B=[]; seen=[]
    for n,m in model.named_modules():
        if isinstance(m,nn.ModuleList) and len(m)>1 and all(any(True for _ in b.parameters()) for b in m) and not any(n.startswith(x+'.') for x in seen): seen.append(n); B+=[_Block(e,f'{n}.{i}',b) for i,b in enumerate(m)]
    room=keep_gb*1e9; assert not any(k.endswith('.step') for k in e.k),'these files have the old 4-bit layout: squeeze the model again'
    for a,b in zip(B,B[1:]+B[:1]): a.next=b
    for b in B:
        z=sum(p.numel() for p in b.m.parameters())*torch.tensor([],dtype=dtype).element_size()
        if z<=room: b.keep=True; room-=z
        b.m.register_forward_pre_hook(b.load); b.m.register_forward_hook(b.free)
    inside=tuple(x+'.' for x in seen)
    for n,p in list(model.named_parameters()):
        if not (inside and n.startswith(inside)) and (n in e.k or n+'.q4' in e.k): _put(model,n,e.now(n))
    for m in model.modules():
        for n,b in list(m._buffers.items()):
            if b is not None: m._buffers[n]=b.to(e.dev)
    for n,_ in list(model.named_buffers()):
        if n in e.k and not (inside and n.startswith(inside)): _put(model,n,e.now(n))
    if hasattr(model,'tie_weights'): model.tie_weights()
    lost=[n for n,p in model.named_parameters() if p.is_meta and not (inside and n.startswith(inside))]; assert not lost,f'the files miss {lost[:3]}. Is a prefix needed?'
    for p in model.parameters():
        if p.is_meta and p.is_floating_point(): p.data=p.data.to(dtype)      # waiting weights report the type they will have
    if isinstance(getattr(type(model),'device',None),property):               # libraries ask the model where it lives; a waiting weight would answer "nowhere"
        model.__class__=type(type(model).__name__,(type(model),),{'device':property(lambda s:e.dev),'dtype':property(lambda s:dtype),'__module__':type(model).__module__})
    e.idle(); B and B[0].ahead(1); model.oneblock=B; return model.eval()

def _keys(j): return set().union(*([set(j)]+[_keys(v) for v in j.values()])) if isinstance(j,dict) else set().union(*map(_keys,j)) if isinstance(j,list) else set()
def pipeline(folder,Pipe=None,device=None,dtype=torch.float16,keep_gb=0):
    """A diffusers pipeline (picture, video, sound) with every part streamed: pipe=oneblock.pipeline('FOLDER'); pipe(prompt='a red fox').images[0]"""
    device=device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    import importlib; folder=Path(folder).resolve(); parts={}; index=json.loads((folder/'model_index.json').read_text())
    D=importlib.import_module('diffusers'); Pipe=Pipe or getattr(D,str(index['_class_name']))
    if not (isinstance(Pipe,type) and issubclass(Pipe,D.DiffusionPipeline)): raise ValueError('not a diffusers pipeline')
    for name,v in index.items():
        if name.startswith('_'): continue
        if not isinstance(v,list): parts[name]=v; continue
        if v[0] is None: parts[name]=None; continue
        if v[0] not in ('diffusers','transformers') or not str(v[1]).isidentifier() or not name.isidentifier(): raise ValueError(f'{name}: only diffusers and transformers parts are loaded, not {v[0]}.{v[1]}')      # model_index.json is not trusted
        if not (folder/name).is_dir(): raise ValueError(f'{name}: no such part in {folder}')      # never fall through to a download by name
        if any((folder/name).rglob('*.py')): raise ValueError(f'{name}: this part ships Python code, which oneblock does not run')
        for c in (folder/name).glob('*config.json'):      # settings that would make the libraries fetch or run something else
            if _keys(json.loads(c.read_text()))&{'auto_map','backbone','use_pretrained_backbone','use_timm_backbone','backbone_config'}: raise ValueError(f'{name}/{c.name} asks for outside code or weights, which oneblock does not load')
        C=getattr(importlib.import_module(v[0]),v[1]); X=importlib.import_module('transformers')
        if not (isinstance(C,type) and issubclass(C,(D.ModelMixin,D.SchedulerMixin,X.PreTrainedModel,X.PreTrainedTokenizerBase,X.ProcessorMixin,X.ImageProcessingMixin,X.FeatureExtractionMixin))): raise ValueError(f'{name}: {v[1]} is not a model, scheduler, tokenizer or processor')      # only these kinds, never a pipeline or an Auto class
        if not issubclass(C,nn.Module): parts[name]=C.from_pretrained(folder/name,local_files_only=True); continue
        with empty(): m=C.from_config(C.load_config(folder/name,local_files_only=True)) if hasattr(C,'load_config') else C(C.config_class.from_pretrained(folder/name,local_files_only=True))
        parts[name]=stream(m,folder,device,dtype,part=name+'/',keep_gb=keep_gb)
    return Pipe(**parts)

class _Odd(nn.Module):          # runs its lists in another order than they are written, uses one block twice, and has a buffer
    def __init__(s): super().__init__(); s.up=nn.ModuleList(nn.Linear(64,64) for _ in range(3)); s.down=nn.ModuleList(nn.Sequential(nn.Linear(64,64),nn.LayerNorm(64)) for _ in range(3)); s.register_buffer('mean',torch.randn(64)); s.end=nn.Linear(64,5)
    def forward(s,x):
        x=x+s.mean
        for b in [*s.down,*s.up,s.up[0]]: x=x+torch.tanh(b(x))
        return s.end(x)
def check():
    import tempfile; from safetensors.torch import save_file; from transformers import LlamaConfig,LlamaForCausalLM,BertConfig,BertModel,ViTConfig,ViTModel
    torch.manual_seed(0); k=dict(hidden_size=128,intermediate_size=256,num_hidden_layers=4,num_attention_heads=4); ids=torch.arange(12)[None]; dev='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    w=torch.randn(96,256); p=pack(w); z=unpack(*p,torch.float32); e=((z-w).norm()/w.norm()).item(); assert e<.09,e
    assert torch.allclose(unpack(*(v.to(dev) for v in p),torch.float32).cpu(),z,atol=1e-5),'the GPU expands 4-bit differently'; print(f'ok 4-bit: random weights come back {e*100:.1f}% off at {sum(v.nbytes for v in p)*8/w.numel():.2f} bits each, the same on {dev} and cpu')
    lc=LlamaConfig(vocab_size=100,**k); bc=BertConfig(vocab_size=100,**k); vc=ViTConfig(image_size=32,patch_size=8,**k); first=lambda o:o if torch.is_tensor(o) else o[0]
    for name,make,x in (('writer (Llama)',lambda:LlamaForCausalLM(lc),ids),('reader (BERT)',lambda:BertModel(bc),ids),('picture (ViT)',lambda:ViTModel(vc),torch.randn(1,3,32,32)),('odd order',_Odd,torch.randn(2,64))):
        d=Path(tempfile.mkdtemp()); (d/'full').mkdir(); m=make().eval(); w={n:v.contiguous().clone() for n,v in m.state_dict().items()}; save_file(w,d/'full/model.safetensors'); m.to(dev,torch.float32); x=x.to(dev)
        with torch.no_grad():
            y=first(m(x)); r=squeeze(d/'full',d/'q4')
            for keep in (0,1):
                with empty(): q=make()
                q=stream(q,d/'full',dev,torch.float32,keep_gb=keep)
                for _ in range(3): assert torch.equal(first(q(x)),y),f'{name}: result differs'
                assert all(b.reads==1 for b in q.oneblock) if keep else all(p.is_meta for b in q.oneblock for p in b.m.parameters()),'memory was not freed'
            with empty(): q=make()
            z=first(stream(q,d/'q4',dev,torch.float32)(x)); e=((z-y).pow(2).mean()/y.pow(2).mean()).sqrt().item()
        assert e<.25,(name,e); print(f'ok {name}: streamed = exactly the same, 4-bit = {r:.1f} times smaller, differs {e*100:.1f}%',flush=True); shutil.rmtree(d)
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['check']: check()
    elif len(a)==2 and a[0]=='look': look(a[1])
    elif len(a)==3 and a[0]=='squeeze': print(f'{squeeze(a[1],a[2]):.1f} times smaller')
    else: sys.exit(__doc__)
