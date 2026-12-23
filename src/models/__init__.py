"""Model registry. Each model file registers its classes with @register("name").

To add a model: copy models/template.py, give it a name, import it below,
and create configs/<name>.yaml with `model: <name>`.
"""
MODELS = {}


def register(name):
    def wrap(cls):
        MODELS[name] = cls
        return cls
    return wrap


def get(name):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    return MODELS[name]


# Import every model file here so its @register runs, e.g.:
# from models import my_model, another_model
from models import bilstm, cnn_bilstm, gru, marbert  # noqa: E402,F401
