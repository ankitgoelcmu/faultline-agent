import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path
import tau2_faults
import tau2

def relative(path):
    return str(Path(path).resolve().relative_to(Path.cwd()))

dist = md.distribution("tau2-faults")
module = Path(tau2_faults.__file__).resolve()
assert sys.version_info[:3] == (3, 12, 13) and __debug__
assert dist.version == "0.1.0"
assert module == dist.locate_file("tau2_faults/__init__.py").resolve()
assert module.is_relative_to(Path("env").resolve())
assert module.read_bytes() == Path("plugin/src/tau2_faults/__init__.py").read_bytes()
assert relative(tau2.__file__) == "bench/src/tau2/__init__.py"
info = dict(python=platform.python_version(), system=platform.system(),
    machine=platform.machine(), uv=sys.argv[2], benchmark=sys.argv[1],
    plugin="ce715c35cfaaf1efb8f05056f498129e3cced0c6",
    imports=[relative(module), relative(tau2.__file__)],
    packages={d.name:d.version for d in md.distributions()})
Path("environment.json").write_text(json.dumps(info, sort_keys=True, indent=2)+"\n")
