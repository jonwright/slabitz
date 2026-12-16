#!/usr/bin/env python
"""Keep the Python sources in the subset that runs on Python 2.7 and 3.

Usage:  python tools/lint_py.py [--list] [FILE ...]

With no FILE it checks every tracked *.py outside third_party/. Run it
with both interpreters (CI does, and so does `sbz lint`):

  python3   parses each file and flags syntax and library calls that
            Python 2.7 lacks, and Python 2 names that Python 3 lacks;
  python2.7 additionally proves that each file compiles there.

Each finding is printed as `path:line: CODE message`; the exit status is 1
if there is any. Codes:

  SYNTAX   Python 3 only syntax (f-string, nonlocal, keyword-only args, ...)
  LIB      Python 3 only library call, keyword or module (subprocess.run, ...),
           or a test that Python 2 answers differently (isinstance(x, int))
  BUILTIN  Python 3 only builtin (FileNotFoundError, ...) or Python 2 only
           name (xrange, unicode, ...) not defined in the file
  FUTURE   print() without `from __future__ import print_function`, or `/`
           without `from __future__ import division`
  ASCII    non-ASCII byte in the source
  COMPILE  the file does not compile under the running interpreter

An import inside `try:` with an `except ImportError` (or broader) handler,
or under an `if` that tests `sys.version_info`, is a compat shim and is not
flagged; neither is a name the file defines itself. Python 3 only code is
allowed only in exceptional cases (AGENTS.md): mark the line with a comment
`# py3-only: <reason>`, or the whole file with `# py3-only-file: <reason>`
in its first five lines. A bare marker without a reason is a finding.
"""
from __future__ import print_function, division

import ast
import os
import re
import subprocess
import sys

PY3 = sys.version_info[0] >= 3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = ('third_party/',)

# module.attr (or "from module import attr") missing in Python 2.7
PY3_ATTRS = set("""
subprocess.run subprocess.DEVNULL subprocess.TimeoutExpired subprocess.CompletedProcess
shutil.which shutil.get_terminal_size shutil.disk_usage
time.perf_counter time.perf_counter_ns time.monotonic time.process_time time.time_ns
os.cpu_count os.replace os.scandir os.fsencode os.fsdecode os.get_terminal_size
os.sched_getaffinity
math.inf math.nan math.isclose math.gcd math.prod math.isqrt math.comb
tempfile.TemporaryDirectory functools.lru_cache functools.partialmethod
functools.singledispatch functools.cached_property
itertools.accumulate itertools.zip_longest
threading.get_ident threading.Barrier threading.main_thread
contextlib.suppress contextlib.ExitStack contextlib.redirect_stdout
contextlib.nullcontext types.SimpleNamespace sys.base_prefix sys.getswitchinterval
struct.iter_unpack base64.b85encode base64.b85decode int.from_bytes
importlib.util importlib.machinery importlib.reload importlib.resources
""".split())

# modules missing from the Python 2.7 standard library
PY3_MODULES = set("""
pathlib concurrent typing dataclasses enum asyncio statistics selectors
ipaddress lzma secrets contextvars faulthandler queue configparser builtins
_thread http urllib.request urllib.parse urllib.error xmlrpc tkinter socketserver
html reprlib copyreg compression tomllib zoneinfo graphlib venv zipapp
""".split())

# method names that only Python 3 types have (receiver unknown: may need a
# py3-only marker if the receiver really is, e.g., a float)
PY3_METHODS = {
    'to_bytes': 'int.to_bytes is Python 3; use struct.pack',
    'from_bytes': 'int.from_bytes is Python 3; use struct.unpack',
    'hex': 'bytes.hex() is Python 3; use binascii.hexlify(...).decode()',
    'casefold': 'str.casefold is Python 3',
    'isascii': 'str.isascii is Python 3.7',
    'removeprefix': 'str.removeprefix is Python 3.9',
    'removesuffix': 'str.removesuffix is Python 3.9',
    'format_map': 'str.format_map is Python 3',
    'isidentifier': 'str.isidentifier is Python 3',
    'choices': 'random.choices is Python 3.6; bisect over the cumulative weights '
               'on one random() draw (same stream)',
}

# keyword arguments that Python 2.7 does not accept
PY3_KEYWORDS = [
    ('print', 'flush', 'print(flush=) is Python 3; call sys.stdout.flush()'),
    ('makedirs', 'exist_ok', 'os.makedirs(exist_ok=) is Python 3; check os.path.isdir first'),
    ('open', 'encoding', 'open(encoding=) is Python 3; use io.open'),
    ('open', 'newline', 'open(newline=) is Python 3; use io.open'),
    ('open', 'errors', 'open(errors=) is Python 3; use io.open'),
    ('max', 'default', 'max(default=) is Python 3'),
    ('min', 'default', 'min(default=) is Python 3'),
    ('zip', 'strict', 'zip(strict=) is Python 3.10'),
]
SUBPROCESS_FUNCS = set('call check_call check_output Popen run'.split())
SUBPROCESS_KEYWORDS = set('timeout text capture_output encoding errors'.split())

PY3_BUILTINS = set("""
FileNotFoundError FileExistsError PermissionError TimeoutError ConnectionError
BrokenPipeError ChildProcessError ProcessLookupError InterruptedError
IsADirectoryError NotADirectoryError ModuleNotFoundError RecursionError
ConnectionResetError ConnectionRefusedError BlockingIOError ResourceWarning
ascii breakpoint
""".split())
PY2_BUILTINS = set("""
xrange unicode basestring long raw_input unichr reduce execfile file cmp
apply buffer intern coerce
""".split())
PY2_METHODS = set('iteritems itervalues iterkeys has_key viewitems viewkeys viewvalues'.split())

MARK_LINE = re.compile(r'#\s*py3-only:\s*(\S.*)?$')
MARK_FILE = re.compile(r'#\s*py3-only-file:\s*(\S.*)?$')


def tracked_files():
    try:
        out = subprocess.check_output(['git', 'ls-files', '*.py'], cwd=ROOT)
        names = out.decode('ascii', 'replace').split('\n')
    except (OSError, subprocess.CalledProcessError):
        names = []
        for d, dirs, files in os.walk(ROOT):
            dirs[:] = [x for x in dirs if not x.startswith('.') and x != 'build']
            for f in files:
                if f.endswith('.py'):
                    names.append(os.path.relpath(os.path.join(d, f), ROOT))
    return sorted(n for n in names
                  if n and not any(n.startswith(s) for s in SKIP_DIRS))


def dotted(node):
    """'a.b.c' for a Name/Attribute chain, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return '.'.join(reversed(parts))
    return None


def handler_catches_import(handlers):
    for h in handlers:
        if h.type is None:
            return True
        types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        for t in types:
            if dotted(t) in ('ImportError', 'ModuleNotFoundError', 'Exception',
                             'BaseException', 'AttributeError'):
                return True
    return False


def tests_version(test):
    for n in ast.walk(test):
        d = dotted(n) if isinstance(n, (ast.Attribute, ast.Name)) else None
        if d and ('version_info' in d or d in ('PY2', 'PY3', 'six.PY2', 'six.PY3')):
            return True
    return False


class Checker(ast.NodeVisitor):

    def __init__(self, path, lines):
        self.path = path
        self.lines = lines
        self.found = []
        self.guarded = 0
        self.defined = set()
        self.futures = set()
        self.print_line = None
        self.div_line = None

    def add(self, node, code, msg):
        if self.guarded and code in ('LIB', 'BUILTIN'):
            return  # inside a version test or an ImportError fallback
        line = getattr(node, 'lineno', 1)
        text = self.lines[line - 1] if 0 < line <= len(self.lines) else ''
        m = MARK_LINE.search(text)
        if m:
            if m.group(1):
                return
            msg += ' (py3-only marker needs a reason)'
        self.found.append((line, code, msg))

    # -- collect names the file defines, so shims are not flagged
    def collect(self, tree):
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                self.defined.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                self.defined.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    self.defined.add((a.asname or a.name).split('.')[0])
                if isinstance(n, ast.ImportFrom) and n.module == '__future__':
                    for a in n.names:
                        self.futures.add(a.name)
            elif PY3 and isinstance(n, ast.arg):
                self.defined.add(n.arg)

    def generic_visit(self, node):
        name = type(node).__name__
        syn = {
            'JoinedStr': 'f-string; use "...".format() or %',
            'Nonlocal': 'nonlocal; use a mutable holder (list or dict)',
            'YieldFrom': 'yield from; loop and yield',
            'Await': 'await', 'AsyncFunctionDef': 'async def',
            'AsyncFor': 'async for', 'AsyncWith': 'async with',
            'NamedExpr': 'assignment expression (:=)',
            'AnnAssign': 'variable annotation',
            'MatMult': '@ operator; use numpy.dot',
        }.get(name)
        if syn:
            self.add(node, 'SYNTAX', syn)
        ast.NodeVisitor.generic_visit(self, node)

    def visit_FunctionDef(self, node):
        a = node.args
        if getattr(a, 'kwonlyargs', None):
            self.add(node, 'SYNTAX', 'keyword-only arguments in %s()' % node.name)
        if getattr(a, 'posonlyargs', None):
            self.add(node, 'SYNTAX', 'positional-only arguments in %s()' % node.name)
        anns = [getattr(node, 'returns', None)]
        if PY3:
            for x in a.args + getattr(a, 'kwonlyargs', []) + getattr(a, 'posonlyargs', []):
                anns.append(x.annotation)
            for x in (a.vararg, a.kwarg):
                anns.append(x.annotation if x is not None else None)
        if any(x is not None for x in anns):
            self.add(node, 'SYNTAX', 'annotations in %s()' % node.name)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        if getattr(node.args, 'kwonlyargs', None):
            self.add(node, 'SYNTAX', 'keyword-only arguments in lambda')
        self.generic_visit(node)

    def visit_Raise(self, node):
        if getattr(node, 'cause', None) is not None:
            self.add(node, 'SYNTAX', 'raise ... from ...')
        self.generic_visit(node)

    def _starred_target(self, targets, node):
        for t in targets:
            for n in ast.walk(t):
                if type(n).__name__ == 'Starred':
                    self.add(node, 'SYNTAX', 'starred assignment target (a, *b = ...)')
                    return

    def visit_Assign(self, node):
        self._starred_target(node.targets, node)
        self.generic_visit(node)

    def visit_For(self, node):
        self._starred_target([node.target], node)
        self.generic_visit(node)

    def _starred_literal(self, node):
        if isinstance(getattr(node, 'ctx', ast.Load()), ast.Load):
            for e in node.elts:
                if type(e).__name__ == 'Starred':
                    self.add(node, 'SYNTAX', 'unpacking (*x) inside a literal')
                    break
        self.generic_visit(node)

    visit_List = visit_Tuple = visit_Set = _starred_literal

    def visit_Dict(self, node):
        if any(k is None for k in node.keys):
            self.add(node, 'SYNTAX', 'unpacking (**x) inside a dict literal')
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Div) and self.div_line is None:
            self.div_line = node
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.Div) and self.div_line is None:
            self.div_line = node
        self.generic_visit(node)

    def visit_Print(self, node):  # Python 2 parse of print without the future import
        if self.print_line is None:
            self.print_line = node
        self.generic_visit(node)

    def visit_Call(self, node):
        func = dotted(node.func)
        short = func.split('.')[-1] if func else None
        if PY3:
            stars = [i for i, a in enumerate(node.args) if type(a).__name__ == 'Starred']
            if len(stars) > 1 or (stars and stars[0] != len(node.args) - 1):
                self.add(node, 'SYNTAX', 'more than one *args, or positional after *args')
            seen_kw = False
            for k in node.keywords:
                if k.arg is None:
                    if seen_kw:
                        self.add(node, 'SYNTAX', 'more than one **kwargs in a call')
                    seen_kw = True
                elif seen_kw:
                    self.add(node, 'SYNTAX', 'keyword argument after **kwargs')
        if func == 'print' and self.print_line is None:
            self.print_line = node
        if func == 'isinstance' and len(node.args) == 2:
            t = node.args[1]
            names = [dotted(e) for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
            if 'int' in names and 'long' not in names:
                self.add(node, 'LIB', 'isinstance(x, int) misses long on Python 2 (big '
                         'pointers, sizes): use numbers.Integral')
        if func == 'super' and not node.args:
            self.add(node, 'LIB', 'super() without arguments; use super(Class, self)')
        if func == 'bytes' and len(node.args) == 1 and not node.keywords:
            a = node.args[0]
            const = getattr(ast, 'Constant', None) if PY3 else ast.Str
            is_str = const is not None and isinstance(a, const) and \
                isinstance(getattr(a, 'value' if PY3 else 's'), (str, bytes))
            from_ba = isinstance(a, ast.Call) and dotted(a.func) == 'bytearray'
            if not (is_str or from_ba):
                self.add(node, 'LIB', 'bytes(x) is str(x) in Python 2 (text, not the '
                         'buffer; bytes([1, 2]) is "[1, 2]"): use x.tobytes() (numpy), '
                         'bytes(bytearray(x)) or py23.as_bytes(x)')
        kws = [k.arg for k in node.keywords if k.arg]
        for fname, kw, msg in PY3_KEYWORDS:
            if short == fname and kw in kws and func in (fname, 'os.' + fname, 'builtins.' + fname):
                self.add(node, 'LIB', msg)
        if func and func.startswith('subprocess.') and short in SUBPROCESS_FUNCS:
            bad = sorted(SUBPROCESS_KEYWORDS.intersection(kws))
            if bad:
                self.add(node, 'LIB', 'subprocess keyword(s) %s are Python 3' % ', '.join(bad))
        if isinstance(node.func, ast.Attribute):
            m = node.func.attr
            # s.split(maxsplit=n): Python 3 (a regex .split(s, maxsplit=n) has a positional
            # argument, and takes the keyword on 2.7 too)
            if m in ('split', 'rsplit') and 'maxsplit' in kws and not node.args:
                self.add(node, 'LIB', 'str.%s(maxsplit=) is Python 3; use %s(None, n)' % (m, m))
            if m in PY3_METHODS and not (m == 'hex' and node.args):
                if not (func in PY3_ATTRS):
                    self.add(node, 'LIB', PY3_METHODS[m])
            if m in PY2_METHODS:
                self.add(node, 'BUILTIN', '.%s() is Python 2 only' % m)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        d = dotted(node)
        if d in PY3_ATTRS and d.split('.')[0] not in ('self',):
            self.add(node, 'LIB', '%s is Python 3' % d)
            return
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id not in self.defined:
            if node.id in PY3_BUILTINS:
                self.add(node, 'BUILTIN', '%s is Python 3 (define a fallback, e.g. '
                         'FileNotFoundError = IOError under a try)' % node.id)
            elif node.id in PY2_BUILTINS:
                self.add(node, 'BUILTIN', '%s is Python 2 only' % node.id)

    def _namespace_pkg(self, node, mod):
        # import a.b.c: every directory a/, a/b/ of the repository on the way
        # needs an __init__.py (Python 2 has no namespace packages)
        parts = mod.split('.')
        for i in range(1, len(parts)):
            d = os.path.join(ROOT, *parts[:i])
            if os.path.isdir(d) and not os.path.isfile(os.path.join(d, '__init__.py')):
                self.add(node, 'LIB', 'import of %s: %s/ has no __init__.py (a namespace '
                         'package, Python 3 only)' % (mod, '/'.join(parts[:i])))
                return

    def _imports(self, node, names, ns_check=None):
        for mod in (names if ns_check is None else ns_check):
            self._namespace_pkg(node, mod)
        for mod in names:
            top = mod.split('.')[0]
            if mod in PY3_MODULES or top in PY3_MODULES or mod in PY3_ATTRS:
                self.add(node, 'LIB', 'import of %s: not in the Python 2.7 standard library '
                         '(wrap in try/except ImportError if there is a fallback)' % mod)

    def visit_Import(self, node):
        self._imports(node, [a.name for a in node.names])

    def visit_ImportFrom(self, node):
        if node.module and node.level == 0:
            names = [node.module] + ['%s.%s' % (node.module, a.name) for a in node.names]
            self._imports(node, names, ns_check=names[1:2])

    def visit_Try(self, node):
        # Python 2 splits Try into TryExcept (no finalbody) and TryFinally
        # (no handlers, no orelse)
        handlers = getattr(node, 'handlers', [])
        guard = handler_catches_import(handlers)
        self.guarded += guard
        for n in node.body:
            self.visit(n)
        self.guarded -= guard
        for n in handlers + getattr(node, 'orelse', []) + getattr(node, 'finalbody', []):
            self.visit(n)

    visit_TryExcept = visit_TryFinally = visit_TryStar = visit_Try

    def visit_If(self, node):
        guard = tests_version(node.test)
        self.visit(node.test)
        self.guarded += guard
        for n in node.body + node.orelse:
            self.visit(n)
        self.guarded -= guard


def check(path):
    full = os.path.join(ROOT, path)
    with open(full, 'rb') as f:
        raw = f.read()
    found = []
    for i, line in enumerate(raw.split(b'\n')):
        if any(c > 127 for c in bytearray(line)):
            found.append((i + 1, 'ASCII', 'non-ASCII byte'))
    text = raw.decode('ascii', 'replace')
    lines = text.split('\n')
    for l in lines[:5]:
        m = MARK_FILE.search(l)
        if m:
            if m.group(1):
                return found
            found.append((1, 'SYNTAX', 'py3-only-file marker needs a reason'))
    try:
        tree = compile(text, path, 'exec', ast.PyCF_ONLY_AST)
    except SyntaxError as e:
        found.append((e.lineno or 1, 'COMPILE', 'does not compile under Python %d.%d: %s'
                      % (sys.version_info[0], sys.version_info[1], e.msg)))
        return found
    c = Checker(path, lines)
    c.collect(tree)
    c.visit(tree)
    found += c.found
    if c.print_line is not None and 'print_function' not in c.futures:
        found.append((c.print_line.lineno, 'FUTURE',
                      'print without "from __future__ import print_function"'))
    if c.div_line is not None and 'division' not in c.futures:
        found.append((c.div_line.lineno, 'FUTURE',
                      '/ without "from __future__ import division" (use // for floor division)'))
    return found


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    files = args or tracked_files()
    total = 0
    bad_files = []
    for path in files:
        rel = os.path.relpath(os.path.abspath(path), ROOT) if args else path
        res = sorted(set(check(rel)))
        total += len(res)
        if res:
            bad_files.append(rel)
        for line, code, msg in res:
            print('%s:%d: %s %s' % (rel, line, code, msg))
    if '--list' in argv:
        for f in bad_files:
            print(f)
    print('lint_py (Python %d.%d): %d files checked, %d findings in %d files'
          % (sys.version_info[0], sys.version_info[1], len(files), total, len(bad_files)))
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
