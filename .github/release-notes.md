Bob 1.2.2

- **Faster pictures:** rendering takes about 5% less time on average, up to 13% less in scenes with many parts, such as buildings.
- **Faster characters:** walking characters build in 20% less time, game characters in 12% less.
- **Smaller:** 8 KB less, now 1,138,745 bytes on Linux.
- **Cuts that end flush with a surface** go all the way through on parts of 4,096 faces and more. Before, some holes could keep a thin lid.
- **Bevels** have the right width on corners that are not square, `section` cuts through corners cleanly, and `shell` trims walls that would pass through themselves.
- **Clear errors in place of crashes:** a script that makes nothing to render, and films whose size or snow changes from frame to frame.
- **Batches keep every file:** two scripts that would write the same picture give an error and no longer overwrite each other.
- **Parts with a face in the same plane:** the part added later shows, always. Some pictures look a little different because of this.
- **bob-gpu:** people ran the check of 1.2.1 on RTX 2050, 4070 and 4090 laptop cards, on Windows 11 and in WSL, and it passed on all of them. Users report that it also passed on a first AMD card, a Radeon 880M on Linux. AMD stays experimental: Windows and all other kinds of AMD card have not run yet. `bob-gpu check` tests yours and writes one file to send.
- **Mac graphics cards:** Metal draws picture textures as well. Experimental, like all of Metal.
- **Shells** whose wall has no room anywhere stay solid and say so. Before, a few came out with a tiny hole.
- **New tool:** `tools/glb_merge.py` joins the parts of one material, for fewer draw calls in games.

Thanks to everyone who sent fixes and reports: Adam Hamilton, EagleEye-0101, flawnull, kozhini, passeth, reneleonhardt, SalmanDEmad, ShuaixinHuang, Simon Driescher, sivasaiboggu and YichengQiao.

The proved program for 64-bit Linux is `bob-linux-x86_64`. Install: see the [README](https://github.com/bndrwe/bob#readme).
