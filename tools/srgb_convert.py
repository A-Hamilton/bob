#!/usr/bin/env python3
"""Rewrite the colours of .pipe scripts written for Bob before 1.0, which read colours as
linear light, as sRGB numbers (as Bob 1.0 and CSS read them), so they look the same.

    python3 tools/srgb_convert.py a.pipe b.pipe ...    rewrite in place
    python3 tools/srgb_convert.py --check a.pipe ...   list the files still to convert

Converts number tuples (and single numbers) given to color=, color2=, emissive=, edge=,
sss_color=, fog_color=, sun_color=, to top=, horizon=, bottom= and glow= inside world() or
sky(), and the numbers of color(r, g, b); a fourth number (alpha) stays. Each converted file
gets a marker line and is skipped next time. A colour built from an expression is left as it
is, with a warning.
"""
import re
import sys

MARK = "# colours: sRGB"
ANY = {"color", "color2", "emissive", "edge", "sss_color", "fog_color", "sun_color"}
SKY = {"top", "horizon", "bottom", "glow"}
GAP = r"(?:\s|#.*\n)*"
NUMBER = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
NUM = re.compile(GAP + "(?:[rgb]" + GAP + "=" + GAP + ")?(" + NUMBER + ")" + GAP + "$")
STR = re.compile(r"\"[^\"]*\"|'[^']*'")
ARG_TOKEN = re.compile(STR.pattern + r"|#.*|[][(){},]")
# What follows a value that is only a part of an expression, as in (r, g, b) * k.
MORE = re.compile(GAP + r"([-+*/%<>=!|\[]|(if|and|or)\b)")
WORD = re.compile(r"([A-Za-z_]\w*)\s*")
EQUAL = re.compile(r"=(?!=)" + GAP)
VALUE = re.compile(NUMBER)


def srgb(c):
    """Linear to sRGB, rounded to 3 decimals (4 if that is far closer for a dark value)."""
    s = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    lin = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    r = round(s, 3)
    if c > 0 and abs(lin(r) - c) > 0.01 * c:
        r = round(s, 4)
    return f"{r:.4f}".rstrip("0").rstrip(".") if r else "0"


def arguments(text, start):
    """Items and closing parenthesis, ignoring punctuation in strings and comments."""
    out, depth, first = [], 0, start + 1
    for m in ARG_TOKEN.finditer(text, first):
        ch = m.group()
        if ch in "([{":
            depth += 1
        elif ch == ")" and depth == 0:
            return out + [text[first:m.start()]], m.start()
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[first:m.start()])
            first = m.end()
    return [], len(text)


def conv_items(items, where, warn):
    done = []
    for i, it in enumerate(items):
        number = NUM.match(it)
        if i < 3 and number:
            a, b = number.span(1)
            done.append(it[:a] + srgb(float(it[a:b])) + it[b:])
        else:
            if i < 3 and it.strip():
                warn(f"{where}: colour part {it.strip()!r} is an expression, left linear")
            done.append(it)
    return done


def convert(text, name):
    warns = []
    warn = lambda m: warns.append(f"{name}: {m}")
    out, i, stack, n = [], 0, [], len(text)
    line = 1
    after_pipe = False
    while i < n:
        ch = text[i]
        if ch == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(text[i:j])
            i = j
            continue
        piped = after_pipe
        if not ch.isspace():
            after_pipe = ch == "|"
        if ch in "\"'":
            j = text.find(ch, i + 1)
            j = n - 1 if j < 0 else j
            out.append(text[i:j + 1])
            line += text.count("\n", i, j + 1)
            i = j + 1
            continue
        m = WORD.match(text, i)
        if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_.")):
            word, rest = m.group(1), m.end()
            call = stack[-1] if stack else ""
            kw = EQUAL.match(text, rest)
            is_col = word in ANY or (word in SKY and call in ("world", "sky"))
            if kw and is_col and stack:
                v = kw.end()
                if v < n and text[v] == "(":
                    items, j = arguments(text, v)
                    if items and not MORE.match(text, j + 1):
                        items = conv_items(items, f"line {line}", warn)
                        out.append(text[i:v + 1] + ",".join(items) + ")")
                        line += text[i:j + 1].count("\n")
                        i = j + 1
                        continue
                nm = VALUE.match(text, v)
                if nm and not MORE.match(text, nm.end()):
                    out.append(text[i:v] + srgb(float(nm.group(0))))
                    line += text[i:v].count("\n")
                    i = nm.end()
                    continue
                s = STR.match(text, v)  # "#rrggbb" alone is sRGB already
                if not s or MORE.match(text, s.end()):
                    warn(f"line {line}: {word}= is not plain numbers, left linear")
            if word == "color" and rest < n and text[rest] == "(" and not kw:
                items, j = arguments(text, rest)
                # color(r, g, b[, a]) or color(part, r, g, b[, a]) or color((r, g, b))
                # After a pipe the part is implicit, even when red is an expression.
                # alpha= and part= can stand anywhere between the three numbers.
                at = [a for a, it in enumerate(items) if not re.match(GAP + r"(alpha|part)\b" + GAP + "=(?!=)", it)]
                at = at[1 if not piped and len(at) >= 4 and not NUM.match(items[at[0]]) else 0:][:3]
                if len(at) == 3:
                    for a, it in zip(at, conv_items([items[a] for a in at], f"line {line}", warn)):
                        items[a] = it
                    out.append(text[i:rest + 1] + ",".join(items) + ")")
                    line += text[i:j + 1].count("\n")
                    i = j + 1
                    continue
                last = items[-1].strip() if items else ""
                s = STR.match(last)
                if last and (not s or MORE.match(last, s.end())):
                    warn(f"line {line}: color() is not called with three plain numbers, left linear")
            out.append(text[i:rest])
            line += text[i:rest].count("\n")
            if rest < n and text[rest] == "(":
                stack.append(word)
                out.append("(")
                rest += 1
            i = rest
            continue
        if ch == "(":
            stack.append("")
        elif ch == ")" and stack:
            stack.pop()
        elif ch == "\n":
            line += 1
        out.append(ch)
        i += 1
    return "".join(out), warns


def main(argv):
    check = "--check" in argv
    files = [a for a in argv if a != "--check"]
    todo = 0
    for f in files:
        # newline="" keeps the file's own line endings: text mode would turn CRLF
        # into LF on the way in and the platform's ending on the way out.
        with open(f, encoding="utf-8", newline="") as source:
            text = source.read()
        if MARK in text and any(m.group().startswith(MARK) for m in ARG_TOKEN.finditer(text)):
            continue
        new, warns = convert(text, f)
        for w in warns:
            print("warning:", w, file=sys.stderr)
        if new == text:
            continue
        if check:
            todo += 1
            print(f)
            continue
        eol = "\r\n" if "\r\n" in text else "\n"
        if not new.endswith("\n"):
            new += eol
        with open(f, "w", encoding="utf-8", newline="") as target:
            target.write(new + MARK + " (tools/srgb_convert.py)" + eol)
    return 1 if check and todo else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
