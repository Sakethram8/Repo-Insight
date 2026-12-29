# common_names.py
"""Method names too common to say whose they are. (Imports nothing: read by languages/ and value_types.py.)"""

from __future__ import annotations

# Methods of strings, files, containers and the like. `x.append()` on an unknown x says
# nothing about the one class here that happens to define append().
COMMON_METHODS = frozenset(name for kind in (str, bytes, list, dict, set, int, float, tuple, object)
                           for name in dir(kind)) | frozenset({
    "read", "write", "close", "open", "flush", "seek", "readline", "readlines", "writelines", "fileno",
    "appendleft", "popleft", "acquire", "release", "wait", "notify", "put", "get_nowait", "put_nowait",
    "start", "run", "stop", "cancel", "done", "result", "send", "recv", "connect", "disconnect", "execute",
    "fetchone", "fetchall", "commit", "rollback", "cursor", "save", "load", "dump", "dumps", "loads", "parse",
    "group", "groups", "match", "search", "sub", "findall", "info", "debug", "warning", "error", "exception",
    "log", "exists", "mkdir", "unlink", "resolve", "is_file", "is_dir", "read_text", "write_text", "glob",
    "iterdir", "name", "value", "mean", "sum", "min", "max", "reshape", "astype", "numpy", "item", "tolist",
    "to", "cpu", "cuda", "detach", "forward", "backward", "step", "eval", "train", "size", "shape", "apply",
    "call", "invoke", "process", "handle", "create", "delete", "add_argument", "parse_args", "set", "reset",
    "json", "text", "post", "request", "patch", "head", "options", "submit", "map", "shutdown", "render",
    "validate", "register", "filter", "all", "first", "last", "count", "order_by", "query", "refresh"})

# The same for JavaScript: arrays, strings, maps, promises, the DOM, a logger, an HTTP client.
JS_COMMON_METHODS = frozenset("""
    push pop shift unshift slice splice concat join reverse sort indexOf lastIndexOf includes find findIndex
    findLast filter map forEach reduce reduceRight some every flat flatMap fill keys values entries at length
    charAt charCodeAt codePointAt startsWith endsWith padStart padEnd repeat replace replaceAll split substring
    substr toLowerCase toUpperCase trim trimStart trimEnd match matchAll search normalize localeCompare
    get set has add delete clear size then catch finally resolve reject all race any allSettled call apply bind
    toString toJSON valueOf toFixed toISOString getTime now parse stringify assign freeze create from isArray of
    addEventListener removeEventListener dispatchEvent querySelector querySelectorAll getElementById append
    appendChild removeChild remove insertBefore setAttribute getAttribute closest contains focus blur click select
    scrollTo scrollIntoView preventDefault stopPropagation getBoundingClientRect observe unobserve disconnect
    log info warn error debug trace send open close connect on off once emit subscribe unsubscribe next return
    throw json text blob arrayBuffer post put patch head options request fetch read write end pipe destroy start
    stop run pause resume cancel abort reset init load save update render mount unmount dispose exec test sync
    getState setState dispatch use listen name value current data type id key done submit validate process
    handle execute invoke register count first last query create insert upsert toArray reload refresh
""".split())
