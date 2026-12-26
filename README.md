<img src="docs/logo.png" width="120" alt="oneblock mascot: a smiling soft 3D block">

# oneblock

**Run big open AI models on a normal laptop.** The weights stay on your SSD and pass through memory one block at a time, so a model that needs 24 GB runs in under 8 GB and gives exactly the same result.

![A picture made by FLUX.2 klein 4B running through oneblock](docs/panda.jpg)

[Website](https://pandeyvishwas51-oss.github.io/oneblock/) · [Guide: FLUX.2 klein in under 8 GB](https://pandeyvishwas51-oss.github.io/oneblock/flux-2-klein-low-memory-mac.html) · [30-second film](https://www.instagram.com/vishwas.creates/reel/DhbLlTbqZEW/) · [Product Hunt](https://www.producthunt.com/products/oneblock)

Free, MIT, one Python file. Made for creators who cannot pay for cloud models or a bigger computer.

## Measured

FLUX.2 klein 4B, one 1024×1024 picture, 4 steps, Apple M4 MacBook with 24 GB. Run it yourself with `bench_flux.py`.

| How | Memory peak | Time | Model on disk | Picture |
|---|---|---|---|---|
| The usual way (diffusers, one part at a time) | 23.6 GB | 124 s | 16 GB | reference |
| **oneblock** | **7.6 GB** | **59 s** | 16 GB | **identical, every pixel** |
| **oneblock + 4-bit** | **7.7 GB** | **51 s** | **5.1 GB** | different picture, same look (below) |

The usual way is slower here because it fills the whole 24 GB and the Mac starts swapping. On a machine with plenty of free memory the usual way will be faster. oneblock is for when the model does not fit.

![The usual way on the left, oneblock 4-bit on the right](docs/normal-vs-4bit.jpg)

## Use it

```bash
git clone https://github.com/pandeyvishwas51-oss/oneblock && cd oneblock
pip install -e ".[pictures]"
hf download black-forest-labs/FLUX.2-klein-4B --local-dir flux
python ui.py flux
```

A page opens in your browser. Type a prompt, press **Make picture**. Nothing leaves your computer.

In Python:

```python
import oneblock
pipe = oneblock.pipeline("flux")                       # any diffusers model folder
pipe(prompt="a red fox in snow", num_inference_steps=4, guidance_scale=1.0).images[0].save("fox.png")
```

Make the model three times smaller on disk (once):

```bash
python oneblock.py squeeze flux flux-4bit              # 16 GB becomes 5.1 GB
python ui.py flux-4bit
```

See what a model needs before you download it:

```bash
python oneblock.py look Qwen/Qwen-Image
```

Any PyTorch model, not only diffusers:

```python
with oneblock.empty(): model = TheModel(config)        # builds the model without memory for weights
oneblock.stream(model, "folder-with-safetensors")      # then use the model as usual
```

## How it works

- **Blocks.** Big models repeat one block many times. oneblock finds the blocks by name and keeps only the running one in memory.
- **Read-ahead.** While one block runs, a reader thread fetches the next one from the SSD.
- **Straight to the GPU.** On a Mac the bytes go from the SSD into graphics memory without a copy in between.
- **4-bit.** Weights are stored in groups of 32 with 16 levels each, 4.5 bits per weight with everything counted, and expanded on the GPU.
- **Safe files only.** It reads safetensors and refuses `.bin`/`.pt`, which can run hidden code.
- **Local only.** A model folder can load only models, schedulers, tokenizers and processors from diffusers and transformers. Parts that ship Python code or ask for outside code are refused. Still, use models from sources you trust.

## Honest limits

- Tested on one machine (Apple M4) and one real picture model (FLUX.2 klein 4B), plus small Llama, BERT and ViT models in `python oneblock.py check`. CUDA and CPU use the same code but are not measured yet.
- Video models are not tested yet. They are next.
- 4-bit changes the result. Pictures held up in our test. A voice-cloning model lost likeness to the speaker at 4-bit, so keep voice models at 8-bit or full.
- diffusers has its own disk offloading (`enable_group_offload`). We have not compared against it yet, so we make no claim to beat it.
- The 7.6 GB peak is mostly the text reader's word table and the last step that turns the result into pixels. Lowering it is open work.

## Thanks

The idea of running a model layer by layer from disk comes from [AirLLM](https://github.com/lyogavin/airllm). [Magnitude](https://github.com/magnitudedev/magnitude) showed how far it goes for language models. oneblock brings it to picture and video pipelines through [diffusers](https://github.com/huggingface/diffusers).

## Who made this

[Vishwas Pandey](https://pandeyvishwas51-oss.github.io) · Instagram [@vishwas.creates](https://www.instagram.com/vishwas.creates/) · MIT licence
