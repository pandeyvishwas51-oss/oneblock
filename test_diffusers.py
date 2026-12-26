"""A real diffusers pipeline, tiny and with made-up weights, must give exactly the same picture streamed as normal: python test_diffusers.py"""
import sys,tempfile,torch,oneblock as A; from pathlib import Path
from diffusers import Flux2KleinPipeline,Flux2Transformer2DModel,AutoencoderKLFlux2,FlowMatchEulerDiscreteScheduler
torch.manual_seed(0); d=Path(tempfile.mkdtemp()); dev='mps' if torch.backends.mps.is_available() else 'cpu'
T=Flux2Transformer2DModel(in_channels=16,num_layers=2,num_single_layers=3,attention_head_dim=16,num_attention_heads=2,joint_attention_dim=24,axes_dims_rope=(4,4,4,4),guidance_embeds=False)
V=AutoencoderKLFlux2(down_block_types=('DownEncoderBlock2D',)*2,up_block_types=('UpDecoderBlock2D',)*2,block_out_channels=(32,32),norm_num_groups=8,latent_channels=4,layers_per_block=1,sample_size=32)
for m in (T,V):
    for p in m.parameters(): torch.nn.init.normal_(p,std=.05)          # some weights start at zero, which would hide mistakes
Flux2KleinPipeline(FlowMatchEulerDiscreteScheduler(),V,None,None,T,is_distilled=True).save_pretrained(d)
k=dict(prompt_embeds=torch.randn(1,8,24),height=32,width=32,num_inference_steps=3,guidance_scale=1.0,output_type='pt')
def run(p): return p(**{**k,'prompt_embeds':k['prompt_embeds'].to(dev)},generator=torch.Generator('cpu').manual_seed(1)).images.float().cpu()
a=run(Flux2KleinPipeline.from_pretrained(d,torch_dtype=torch.float32,text_encoder=None,tokenizer=None).to(dev)); p=A.pipeline(d,None,dev,torch.float32); b=run(p); c=run(p)
assert a.std()>.01 and torch.equal(a,b) and torch.equal(a,c),f'pictures differ by {(a-b).abs().max()}'
assert all(q.is_meta for m in (p.transformer,p.vae) for x in m.oneblock for q in x.m.parameters()),'memory was not freed'
print(f'ok: tiny FLUX.2 klein pipeline, {len(p.transformer.oneblock)}+{len(p.vae.oneblock)} blocks streamed, picture exactly equal to the normal run, twice')
