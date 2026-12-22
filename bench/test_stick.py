#!/usr/bin/env python3
"""Patterns, noise and boxed pictures stay on a part that bind() bends."""
from pathlib import Path
import runpy
import unittest

_look = runpy.run_path(str(Path(__file__).with_name("test_default_look.py")))
run, pixels = _look["run"], _look["pixels"]
# An arm along x with its elbow at the origin, bent about z. The camera and the one light, which has no
# place, turn with the forearm.
SCENE = """
turn = %d
rig = skeleton("biped", 1.78, arm_l=(-0.3,0,0), forearm_l=(0,0,0), hand_l=(0.3,0,0), fingers_l=(0.4,0,0))
p = pose(rig, forearm_l=(0,0,turn))
arm = box(0.6,0.1,0.1) | remesh(0.01) | bind(p, ["arm_l","forearm_l"]) | mat(%s)
world(color=(1,1,1), strength=1)
hand = bone(p, "hand_l")
c = hand[0]/0.3
s = hand[1]/0.3
camera(at=(0.2*c+s, 0.2*s-c, 0), look=(0.2*c, 0.2*s, 0), fov=6)
render(size=(80,40), spp=32, ground=false, denoise=false, exposure=0, bloom=0)
"""


class Stick(unittest.TestCase):
    def apart(self, mat):
        """How much the forearm changes between two poses, and how much there is to see on it."""
        a, b = (pixels(run(SCENE % (turn, mat), "a.png")) for turn in (0, 50))
        a, b = ([p[1] for row in x[14:26] for p in row[10:70]] for x in (a, b))
        mean = sum(a) / len(a)
        return sum(abs(x - y) for x, y in zip(a, b)) / len(a), sum(abs(x - mean) for x in a) / len(a)

    def test_patterns_stay(self):
        for mat in ('color=1,color2=0,shader="checker",scale=40', 'color=1,color2=0,shader="noise",scale=30',
                    'color=(.6,.4,.2),color2=(.1,.05,0),shader="wood",scale=20'):
            moved, seen = self.apart(mat + ",roughness=1,wear=0,round=0")
            self.assertGreater(seen, 4, mat)
            self.assertLess(moved, seen / 4, mat)


if __name__ == "__main__":
    unittest.main()
