"""What tools/strip leaves of the Linux program starts, and its headers describe the file.

Usage: BOB=path/to/bob [BOB_WITH_SYMBOLS=path] python3 tools/strip/test_strip.py -v
"""
import os
from pathlib import Path
import struct
import subprocess
import unittest

BIN = Path(__file__).resolve().parents[2] / "bazel-bin"
BOB = Path(os.environ.get("BOB", BIN / "bob")).resolve()
WHOLE = Path(os.environ.get("BOB_WITH_SYMBOLS", BIN / "bob_with_symbols"))
LOAD, DYNAMIC, PAGE = 1, 2, 4096
RELA, RELASZ, RELAENT = 7, 8, 9


def segments(data, kind):
    """(flags, offset, address, bytes in the file, bytes in memory) of each segment of a kind."""
    start, = struct.unpack_from("<Q", data, 32)
    size, count = struct.unpack_from("<HH", data, 54)
    found = []
    for i in range(count):
        t, flags, offset, address, _, filesz, memsz, _ = struct.unpack_from("<IIQQQQQQ", data, start + i * size)
        if t == kind:
            found.append((flags, offset, address, filesz, memsz))
    return found


def memory(data):
    """What the loader reads from the file, by address."""
    return {address: data[offset:offset + filesz] for _, offset, address, filesz, _ in segments(data, LOAD)}


def relocations(data):
    """The table of relocations, as the dynamic segment names it."""
    (_, offset, _, size, _), = segments(data, DYNAMIC)
    named = dict(struct.iter_unpack("<QQ", data[offset:offset + size]))
    for start, part in memory(data).items():
        if start <= named[RELA] < start + len(part):
            at = named[RELA] - start
            return part[at:at + named[RELASZ]], named
    raise AssertionError("no segment holds the table of relocations")


def folded(data):
    """Whether the program starts at what `fold` in tools/strip writes."""
    start, = struct.unpack_from("<Q", data, 24)
    return data[start:start + 2] == b"\x31\xc9"


def made(data):
    """What the start of a folded program writes, by address, and where it goes on, for a program that is loaded at 0."""
    start, = struct.unpack_from("<Q", data, 24)
    to = lambda i: start + i + 4 + struct.unpack_from("<i", data, start + i)[0]
    at, page, writable, go_on = to(5), to(12), to(24), to(95)
    assert (to(36), to(43), to(77)) == (writable, 0, page)
    found = {}
    for address, size in ((page, PAGE), (writable, segments(data, LOAD)[-1][4])):
        out = bytearray()
        while True:
            skip, n = data[at:at + 2]
            out += bytes(skip) + data[at + 2:at + 2 + n]
            at += 2 + n
            if not n:
                break
        found[address] = out + bytes(min(size, 4 * PAGE) - len(out))
    place = 0
    for v, in struct.iter_unpack("<I", data[at:at + 4 * struct.unpack_from("<I", data, start + 48)[0]]):
        place += 8 * (v >> 21)
        struct.pack_into("<Q", found[writable], place, v & 0x1fffff)
        place += 8
    return found, go_on


class Strip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = BOB.read_bytes()

    def test_headers_describe_the_file(self):
        self.assertEqual(self.data[:6], b"\x7fELF\x02\x01")
        self.assertEqual(struct.unpack_from("<Q", self.data, 40), (0,))
        self.assertEqual(struct.unpack_from("<HH", self.data, 60), (0, 0))
        loads = segments(self.data, LOAD)
        for flags, offset, address, filesz, memsz in loads:
            self.assertEqual(offset % PAGE, address % PAGE)
            self.assertLessEqual(filesz, memsz)
            self.assertNotEqual(flags & 3, 3, "writable and executable")
        for a, b in zip(loads, loads[1:]):
            if b[3]:
                self.assertLessEqual(a[1] + a[3], b[1], "in the file")
            self.assertLessEqual(a[2] + a[4], b[2], "in memory")
        self.assertEqual(max(offset + filesz for _, offset, _, filesz, _ in loads), len(self.data))
        entry, = struct.unpack_from("<Q", self.data, 24)
        self.assertTrue(any(flags & 1 and a <= entry < a + n for flags, _, a, n, _ in loads))

    def test_the_start_writes_what_is_not_in_the_file(self):
        if not folded(self.data) or not WHOLE.is_file():
            self.skipTest("needs a folded program and bob_with_symbols")
        whole = WHOLE.read_bytes()
        found, go_on = made(self.data)
        self.assertEqual(go_on, struct.unpack_from("<Q", whole, 24)[0])
        self.assertEqual(relocations(self.data)[1][RELASZ], 0)
        before = memory(whole)
        for address, out in found.items():
            start = max(a for a in before if a <= address)
            old = bytearray(before[start][address - start:][:PAGE])
            old += bytes(PAGE - len(old))
            for place, info, target in struct.iter_unpack("<QQQ", relocations(whole)[0]):
                self.assertEqual(info, 8, "R_X86_64_RELATIVE")
                if address <= place < address + PAGE:
                    struct.pack_into("<Q", old, place - address, target)
            # The linker fills up the last page of a segment with 0xcc.
            self.assertEqual(out[:PAGE].rstrip(b"\0"), old.rstrip(b"\xcc").rstrip(b"\0"))
            self.assertFalse(any(out[PAGE:]))

    def test_table_of_relocations_is_whole(self):
        table, named = relocations(self.data)
        self.assertEqual(len(table), named[RELASZ])
        self.assertEqual(named[RELAENT], 24)
        for _, info, _ in struct.iter_unpack("<QQQ", table):
            self.assertEqual(info, 8, "R_X86_64_RELATIVE")

    def test_nothing_that_the_program_reads_is_lost(self):
        if not WHOLE.is_file():
            self.skipTest("needs bob_with_symbols")
        whole = WHOLE.read_bytes()
        if not folded(self.data):
            self.assertEqual(relocations(self.data)[0], relocations(whole)[0])
        before = memory(whole)
        for flags, offset, address, filesz, _ in segments(self.data, LOAD):
            if address == 0:
                continue
            start = max(a for a in before if a <= address)
            old = before[start][address - start:]
            new = self.data[offset:offset + filesz]
            changed = sum(x != y for x, y in zip(old, new))
            # The two instructions that name the table have four bytes each for its address.
            self.assertLessEqual(changed, 8 if flags & 1 else 0, hex(address))

    def test_data_are_written_at_the_start(self):
        """The writable data are not in the file: a list behind the start tells what they hold."""
        load = segments(self.data, LOAD)[-1]
        if load[3] or folded(self.data):
            self.skipTest("the data are in the file, or `fold` wrote the start")
        start, = struct.unpack_from("<Q", self.data, 24)
        far, near, count = [struct.unpack_from("<I", self.data, start + at)[0] for at in (10, 3, 15)]
        self.assertEqual(start + 14 + far, load[2])
        at, made = start + 7 + near, bytearray()
        for skip, x in struct.iter_unpack("BB", self.data[at:at + 2 * count]):
            made += bytes(skip) + bytes([x])
        self.assertEqual(at + 2 * count, segments(self.data, LOAD)[0][3])
        if not WHOLE.is_file():
            self.skipTest("needs bob_with_symbols")
        whole = WHOLE.read_bytes()
        data = memory(whole)[load[2]]
        self.assertEqual(bytes(made), data[:len(made)])
        # The linker fills up the last page with 0xcc.
        self.assertFalse(any(data[len(made):].rstrip(b"\xcc")))
        # It goes on where the whole program starts.
        back, = struct.unpack_from("<I", self.data, start + 30)
        self.assertEqual(start + 34 + back, struct.unpack_from("<Q", whole, 24)[0])

    def test_it_starts(self):
        for args, text in ((["--version"], None), (["eval", "--json"], "box(10,20,30)\n")):
            done = subprocess.run([BOB, *args], input=text, capture_output=True, text=True, timeout=20)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(done.stdout)


if __name__ == "__main__":
    unittest.main()
