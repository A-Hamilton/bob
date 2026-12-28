Bob 1.3.3

- **Smaller:** the Linux program is 1,249,792 bytes, with every feature still in it.
- **Big textures load in half the time:** a scene with ten large PNG textures starts in 1.5 s instead of 3.2 s.
- **Many colors, one mesh:** `bob eval --merge --out game.glb scene.pipe` writes one mesh with one material, ready for games. `tools/glb_atlas.py` does it for textured parts too, in a texture atlas.
- **Painted models keep their colors:** vertex colors in GLB and glTF files now load.
- **Fewer tokens:** 20 variants in one MCP batch take 66 tokens a model instead of 92. Renders and batches answer in short lines instead of JSON.
- **Motion blur:** films render faster when only the camera moves.
- **Fur in FBX files** follows the body, also when it changes shape.
- **Live preview** watches every mesh and texture format that Bob loads.
- **bob-gpu:** motion blur frames report their full samples and time. A user reports that its check passed on a Radeon RX 6900 XT on Windows 11. AMD stays experimental.
- **Metal:** a fix for glass where it touches other parts.
- Many small fixes in the file readers, the tools and the benchmark scripts.

Thanks to Adam Hamilton, KevinKE93, sangcodex, YichengQiao, AngelPila, mattiaburati, airworlds44, sep-zxy, Simon Driescher, sivasaiboggu and tryu-ai.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,249,792 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
