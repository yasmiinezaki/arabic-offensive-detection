MODELS = {}


# Every model class registers itself with @register("name"), so run.py can find it by the `model:` in its config
def register(name):
    # the decorator itself: it stores the class and gives it back unchanged
    def wrap(cls):
        MODELS[name] = cls
        return cls
    return wrap


# The model class registered under this name, e.g. get("gru") -> GRU
def get(name):
    # a wrong `model:` in the config, show the names that exist
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]


# Import every model file here, so its @register line runs
from models import bilstm, cnn_bilstm, gru, marbert  # noqa: E402,F401
