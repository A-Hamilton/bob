# Bob on NVIDIA and AMD cards (experimental)

`bob-gpu` is one program for 64-bit Linux, WSL included, that traces Bob's pictures on the graphics
card. It is a download of its own: the normal Bob does not change and does not grow. The machine
needs the driver of the card and nothing else for NVIDIA, and ROCm's HIP library for AMD. The C
library has to be glibc 2.34 or later: Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 and what came after.

```sh
curl -LO https://github.com/Bndrwe/bob/releases/download/v1.2/bob-gpu-linux-x86_64
curl -LO https://github.com/Bndrwe/bob/releases/download/v1.2/SHA256SUMS-gpu
sha256sum -c --ignore-missing SHA256SUMS-gpu
mkdir -p ~/.local/bin && install -m 755 bob-gpu-linux-x86_64 ~/.local/bin/bob-gpu
```

```sh
bob-gpu devices                                  # the cards that it can use
bob-gpu render --out house.png house.pipe        # on the fastest card, or on the CPU if there is none
bob-gpu render --gpu ...                         # on the fastest card, an error if there is none
bob-gpu render --device 1 ...                    # on that card of the list
bob-gpu render --cpu ...                         # Bob's own renderer
```

With several scripts in one call (`bob-gpu eval a.pipe b.pipe --out-dir . --ext png`), one scene is
read while the card works on another.

## What has run where

| Card | State |
|---|---|
| NVIDIA A10 (Linux) | runs, pictures checked against the CPU |
| NVIDIA H100 (Linux) | renders films; its pictures were not compared one by one |
| NVIDIA T4 (Linux) | an earlier state ran and was checked; without fur and weather |
| other NVIDIA cards from Maxwell (2014) on | should run: the same code, compiled by the driver. Not tried |
| AMD, all | **only compiled. This code has not run on an AMD card yet** |
| WSL | not tried |
| Windows without WSL | no build yet |

The AMD half is built for 28 kinds of card, from Vega (gfx900) to RDNA 4 (gfx1201). What is known of it: the code
compiles for each of them, asks for nothing that is missing, and the calls to the driver work with
the stand-in below. Benjamin Hornung's ROCm renderer, from which the trees and much of the way to
walk them come ([#104](https://github.com/Bndrwe/bob/pull/104)), did run on a Radeon RX 7900 XTX.

## Try your card

Take `bob-gpu-test.tar.xz` from the [release](https://github.com/Bndrwe/bob/releases/tag/v1.2) and
run it, with Python 3.8 or later:

```sh
tar xf bob-gpu-test.tar.xz && cd bob-gpu-test
python3 check.py             # under 5 minutes: 15 scenes on the card and on the CPU, and how fast
python3 check.py --cards     # the same for every card of the machine
python3 check.py --bench     # against Blender's Cycles on the same card: BLENDER=/path/to/blender
```

The first line of the report says PASSED or what failed. `report.txt` holds all of it: that is what
to send. Without a card of your own, open [colab.ipynb](colab.ipynb) in Google Colab, choose a
machine with a T4 (Runtime, Change runtime type), and upload the archive when it asks.

For AMD, install the HIP runtime of ROCm 5 or later (on Ubuntu: `amdgpu-install --usecase=hip`, or
the package `hip-runtime-amd`), and see that `bob-gpu devices` lists the card. If it does not, it says why.

## What it renders

All of Bob's pictures: glass, metal, coats, fur, photo textures by position or by UVs, HDRI and
physical skies, fog, snow, rain, wet ground, depth of field, motion blur, transparent backdrops, the
denoiser, bloom and tone mapping. The models are made on the CPU. A frame goes to the CPU, with a
note, when a part is too small for its distance from the origin: the card counts in single precision.

Not the same as on the CPU: flakes of snow and a lamp's light in fog are lit by fewer picked samples.
The noise differs, the mean does not.

## Against Cycles

Measured on 2026-12-23 with `check.py --bench`: one NVIDIA A10 (driver 620.70.10), Blender 4.2.23,
Cycles on CUDA, 1280x720, 128 samples of each pixel, 8 bounces, no denoiser, no adaptive sampling, the
same triangles, lights, sky and camera ([the scenes](../../docs/render_compare/equal_time)). Seconds
are the median of three runs after a first one. Noise is the difference from the program's own picture
with 8 times the samples, in steps of 255.

| Scene | Bob: render, whole program | noise | Cycles: render, whole program | noise |
|---|---|---|---|---|
| still (metal, glass, three lamps) | 2.03 s, 2.33 s | 2.58 | 2.81 s, 3.31 s | 2.99 |
| cup (HDRI sky, porcelain, lens blur) | 2.74 s, 3.06 s | 6.87 | 5.36 s, 5.87 s | 6.86 |
| interior (a room lit by the sky) | 3.22 s, 3.57 s | 11.16 | 7.25 s, 7.77 s | 9.07 |

In the interior Bob is noisier for the same samples: for Cycles' noise it would need about 1.5 times as
many. Cycles can also use the card's ray hardware, through OptiX, which Bob cannot; that machine did
not offer OptiX, so it is not in the table and may well be faster. The materials are matched, not equal.

## Build and check

```sh
python3 tools/gpu/build.py            # target/bob-gpu; no card, no CUDA, no ROCm needed
python3 tools/gpu/build.py --standin  # and the stand-in
python3 tools/gpu/build.py --pack     # and target/bob-gpu-test.tar.xz
BOB_GPU_LIB=target/libstandin.so python3 tools/gpu/test_gpu.py
```

It takes rustc, clang and lld 18, and patch. `BOB_AMD_ARCH="gfx1100"` builds for fewer AMD cards.

The kernels are those of the [Metal build](../metal/README.md), one source for all three makers:
[include/](include) gives clang the words of Metal that they use, and [kernels.cpp](kernels.cpp)
starts them. Fur and weather ([fur.h](fur.h), [air.h](air.h), [fall.h](fall.h)) are for these cards
only so far. [bridge.rs](bridge.rs) finds the driver at run time, builds the trees and calls the card.
There is no use of the cards' ray hardware yet.

The stand-in runs the same kernels as ordinary C++ on the CPU, behind the calls of both makers'
drivers. It shows that the kernels are right, not that a card's compiler agrees: a fault that drew
white squares into snow showed on the A10 only. So run `check.py` on a card after changes.
