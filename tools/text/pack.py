#!/usr/bin/env python3
"""Pack src/lines.txt, src/anim.txt, src/spec.txt and src/files.txt into src/packed.rt, which Bob unpacks when it needs them.

Run it after each change to a text. Zopfli makes the data about 450 bytes shorter: with its program on
the PATH it is used, else zlib. With --check it only says whether src/packed.rt has the present texts.
"""
import pathlib, re, shutil, subprocess, sys, tempfile, zlib

SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def texts():
    """Each line of lines.txt, then the motions and the language, then each line of files.txt."""
    lines, anim, spec, files = ((SRC / (n + ".txt")).read_text().removesuffix("\n") for n in ("lines", "anim", "spec", "files"))
    return [*lines.split("\n"), anim, spec, *files.split("\n")]


def deflate(data):
    if shutil.which("zopfli"):
        with tempfile.NamedTemporaryFile() as f:
            f.write(data)
            f.flush()
            return subprocess.run(["zopfli", "--i200", "--deflate", "-c", f.name], stdout=subprocess.PIPE, check=True).stdout
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return c.compress(data) + c.flush()


def module(all_texts, data):
    starts = [len("".join(all_texts[:i])) for i in range(len(all_texts) + 1)]
    lit = "".join("\\x%02x" % b for b in data)
    return f'''// Made by tools/text/pack.py from lines.txt, anim.txt, spec.txt and files.txt. Change those, not this.

/// Where each text starts, the lines, the motions, the language and the file patterns, and where the last one ends.
pub const STARTS: [usize; {len(starts)}] = {starts};

/// All, as deflate (RFC 1951) data after two bytes.
pub const DATA: &[u8] = b"\\0\\0{lit}";
'''


def up_to_date(have, want):
    """Whether the module holds just these texts, however well they are packed."""
    try:
        data = bytes.fromhex(re.search(r'b"\\0\\0([^"]*)"', have)[1].replace("\\x", ""))
        d = zlib.decompressobj(-15)
        same = d.decompress(data) == "".join(want).encode() and d.eof and not d.unused_data
    except (TypeError, ValueError, zlib.error):
        return False
    return same and have == module(want, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        ok = up_to_date((SRC / "packed.rt").read_text(), texts())
        print("ok" if ok else "src/packed.rt is out of date: run tools/text/pack.py")
        sys.exit(not ok)
    (SRC / "packed.rt").write_text(module(texts(), deflate("".join(texts()).encode())))
