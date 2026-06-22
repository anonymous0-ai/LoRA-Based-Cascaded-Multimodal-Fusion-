from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_MODULE_PATH = Path(__file__).with_name("R4-model_audio_only.py")
_SPEC = spec_from_file_location("r4_model_audio_only", _MODULE_PATH)
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

TextOnlyBert = _MODULE.TextOnlyBert
