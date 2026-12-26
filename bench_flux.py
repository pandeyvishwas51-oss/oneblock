"""The numbers in the README, on your machine: python bench_flux.py MODEL_FOLDER normal|stream OUT.png
normal loads one part at a time, the usual careful way. stream is oneblock. Same seed, so the two pictures must be equal."""
import ctypes,os,resource,sys,threading,time,torch,oneblock; from diffusers import Flux2KleinPipeline as Pipe
F,how,out=sys.argv[1:4]; dev='mps' if torch.backends.mps.is_available() else 'cuda'; top=[0]; t0=time.time()
def foot():                                    # on a Mac this counts graphics memory too
    if sys.platform!='darwin': return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
    b=(ctypes.c_uint64*40)(); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(),2,b); return b[9]/1e9
def watch():
    while 1: top[0]=max(top[0],foot()); time.sleep(.05)
threading.Thread(target=watch,daemon=True).start()
prompt='A giant panda in a black suit and gold chain drinking green bamboo juice at a night street stall in India, warm bulb light, blue fog, photorealistic, sharp fur'
k=dict(height=1024,width=1024,num_inference_steps=4,guidance_scale=1.0,generator=torch.Generator('cpu').manual_seed(7))
if how=='normal':
    p=Pipe.from_pretrained(F,transformer=None,vae=None,dtype=torch.float16).to(dev); e=p.encode_prompt(prompt,device=dev)[0]; del p
    img=Pipe.from_pretrained(F,text_encoder=None,tokenizer=None,dtype=torch.float16).to(dev)(prompt_embeds=e,**k).images[0]
else: img=oneblock.pipeline(F)(prompt=prompt,**k).images[0]
img.save(out); print(f'{how}: memory peak {top[0]:.2f} GB, {time.time()-t0:.0f} s')
