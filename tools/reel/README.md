# Release reels

`reel.py` turns a short JSON spec into a video of what changed in a release: renders, old and new
side by side, measured timings and sizes, and real terminal output. It needs Python 3 and ffmpeg
(with drawtext, as in Ubuntu's package); it adds nothing to the Bob binary.

```sh
python3 tools/reel/reel.py tools/reel/v0.1.7.json \
  --new dist/bob-linux-x86_64 --old /path/to/bob-0.1.6 --old /path/to/bob-0.1.5 \
  --out reel.mp4 --sheet sheet.jpg          # add --quick for small, fast renders
```

Output: 1920x1080, 30 fps, H.264 (yuv420p), no audio. Every number on screen is measured in that
run. `--old` can be given more than once; a shot picks the version named in its `"old"` field, or
else the first `--old`. `--print-versions` lists the old versions a spec asks for.
`--shots 2,4` builds only those shots; `--work DIR` keeps the intermediate files.

## Spec

Paths are relative to the spec file. Commands in terminal shots run from that folder, with `bob`
on the PATH as the chosen binary.

```json
{"intro": {"title": "what's new", "caption": "Changes in 0.1.7"},
 "shots": [
  {"kind": "still", "script": "scenes/inst.pipe", "title": "...", "caption": "..."},
  {"kind": "turntable", "script": "scenes/text3d.pipe", "frames": 75, "quick_frames": 24},
  {"kind": "before_after", "script": "scenes/deform.pipe", "old": "0.1.5"},
  {"kind": "timing", "script": "scenes/bevel_hole.pipe", "old": "0.1.5", "metric": "time"},
  {"kind": "timing", "args": ["spec"], "old": "0.1.6", "metric": "tokens"},
  {"kind": "terminal", "old": "0.1.6", "label_versions": true,
   "commands": [{"cmd": "bob eval scenes/typo.pipe", "bin": "old", "max_lines": 3},
                {"cmd": "bob eval scenes/typo.pipe", "bin": "new"}]}]}
```

- `still`: one render with the new binary.
- `turntable`: a render with `--frames`; the script moves its camera with `t`, `frame` and
  `frames` (see `bob spec anim`).
- `before_after`: the same script rendered by the old and the new binary. If the old one fails, its
  panel shows the error.
- `timing`: runs `bob <args> [script]` with both binaries and shows bars. `metric` is `time`
  (best of 3 wall times), `bytes` (of stdout) or `tokens` (tiktoken's o200k if it works offline,
  else bytes / 4).
- `terminal`: types each command and shows its real output.

Each shot also takes `title`, `caption` and `seconds`. A shot that fails is left out with a
message, so the reel still builds. The release workflow builds `bob-<version>-reel.mp4` with
`--quick` when `tools/reel/v<version>.json` exists.
