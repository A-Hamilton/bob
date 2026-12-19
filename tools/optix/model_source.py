"""Locate complete Bob statements without changing the source offsets."""

import re

# Bob strings have no escapes. The sign of a literal belongs to its expression.
_TOKEN = re.compile(
    r"""#[^\n]*|"[^"]*"|'[^']*'|[A-Za-z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"""
    r"""|==|!=|<=|>=|//|\*\*|\n|\S""",
    re.ASCII,
)
_CLOSE = {"(": ")", "[": "]", "{": "}"}


def statements(source):
    """Return lists of re.Match tokens, or [] for unbalanced delimiters.

    As in src/lang.rt, top-level newlines and semicolons break statements
    except before a pipe or after a continuation operator.
    """
    result, line, stack = [], [], []
    split = False
    for token in _TOKEN.finditer(source):
        word = token[0]
        if word.startswith("#"):
            continue
        if word in ("\n", ";"):
            if not stack and line and line[-1][0] not in ("|", "+", "-", "*", "/", "="):
                split = True
            continue
        if split and word != "|":
            result.append(line)
            line = []
        split = False
        if word in _CLOSE:
            stack.append(_CLOSE[word])
        elif word in _CLOSE.values():
            if not stack or stack.pop() != word:
                return []
        elif word in ('"', "'"):
            return []
        line.append(token)
    if stack:
        return []
    if line:
        result.append(line)
    return result


def _split(tokens, separator):
    first = depth = 0
    for index, token in enumerate(tokens):
        word = token[0]
        if not depth and word == separator:
            yield tokens[first:index]
            first = index + 1
        depth += (word in "([{") - (word in ")]}")
    yield tokens[first:]


def _call(tokens):
    if len(tokens) < 3 or tokens[1][0] != "(" or tokens[-1][0] != ")":
        return False
    depth = 1
    for token in tokens[2:-1]:
        depth += (token[0] == "(") - (token[0] == ")")
        if not depth:
            return False
    return depth == 1
