"""Linear-time replacements for two patterns of h11, the HTTP/1.1 parser of this process.

h11 0.16.0 reads header, trailer and chunk-header lines with patterns that backtrack
quadratically on a long run of spaces, so one short answer from a client's server holds
the event loop for seconds: 60 KB took 9.8 s, and no timeout interrupts a regular
expression. httpx, httpx2 and uvicorn (without httptools) all parse through it.

The patterns below accept exactly what h11's own accept, with the same groups
(api/tests/test_h11_linear.py). Importing this module installs them; api/__init__.py
does, so every process of the application has them before it parses anything.

There is nothing to patch with any other version, nor without h11 at all: the durations
of a cell are rendered with the host's own Python (scripts/xpand/render_durations.py),
which has none of the packages. So neither keeps a process from starting; for another
version a test goes red instead.

Delete this module when h11 has a release with the fix (python-hyper/h11 pull request
233), and move the h11 line of api/requirements.txt to that release.
"""

import re

try:
    import h11
except ModuleNotFoundError as error:
    if error.name != "h11":
        raise
    h11 = None

# The version whose private patterns these are; api/requirements.txt pins it.
PATCHED_VERSION = "0.16.0"

if h11 is not None and h11.__version__ == PATCHED_VERSION:
    # Private modules: another version may not have them.
    from h11 import _abnf, _readers

    # As _abnf.header_field, with the whitespace after the colon possessive ("*+"): giving
    # it back never led to a match, and trying cost the square of its length.
    _readers.header_field_re = re.compile(
        rf"(?P<field_name>{_abnf.field_name}):{_abnf.OWS}+"
        rf"(?P<field_value>{_abnf.field_value}){_abnf.OWS}".encode("ascii")
    )
    # As _abnf.chunk_header, with the trailing whitespace only where there is no extension:
    # an extension runs to the end of the line, so it already takes that whitespace.
    _readers.chunk_header_re = re.compile(
        rf"(?P<chunk_size>{_abnf.chunk_size})"
        rf"(?:(?P<chunk_ext>{_abnf.chunk_ext})|{_abnf.OWS})\r\n".encode("ascii")
    )
