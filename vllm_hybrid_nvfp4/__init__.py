"""vLLM general plugin: hybrid NVFP4 linear kernel for sm_120 (RTX PRO 6000).

Registers the "modelopt_hybrid" quantization method. Opt-in only: it activates
solely when a server is launched with --quantization modelopt_hybrid; all other
quantization paths are untouched.
"""

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    # Importing the module runs the @register_quantization_config decorator.
    from . import config  # noqa: F401

    _registered = True
