"""Convert legacy (pre-1.6) GPT-2 pickles into the safe zip format using a whitelisting unpickler."""
import pickle, sys, types, torch

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch", "FloatStorage"), ("torch", "ByteStorage"), ("torch", "LongStorage"), ("torch", "BoolStorage"),
}

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return super().find_class(module, name)

safe = types.ModuleType("safe_pickle")
safe.Unpickler = SafeUnpickler
safe.load = lambda f, **kw: SafeUnpickler(f, **kw).load()
safe.__name__ = "pickle"

for name in sys.argv[1:]:
    src = f"/home/user/models/{name}/pytorch_model.bin"
    sd = torch.load(src, map_location="cpu", weights_only=False, pickle_module=safe)
    sd = {k.replace("transformer.", ""): v for k, v in sd.items()}
    torch.save(sd, f"/home/user/models/{name}/model_safe.pt")
    print(name, len(sd), list(sd.keys())[:6], sum(v.numel() for v in sd.values()) / 1e6, "M params")
