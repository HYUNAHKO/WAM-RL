# Loaded automatically when this dir is on PYTHONPATH. Forces FastWAM to load the original Wan-AI .pth
# T5/VAE files (hash-registered, identical weights) instead of re-downloading converted safetensors
# from ModelScope. No upstream file is modified.
import importlib.abc, importlib.machinery, sys

_TARGET = "fastwam.models.wan22.helpers.loader"

class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        orig = spec.loader.exec_module
        def exec_module(module):
            orig(module)
            f = module._resolve_configs
            def patched(*args, **kwargs):
                kwargs['redirect_common_files'] = False
                if len(args) > 2:
                    args = args[:2]
                return f(*args, **kwargs)
            module._resolve_configs = patched
        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _Hook())
