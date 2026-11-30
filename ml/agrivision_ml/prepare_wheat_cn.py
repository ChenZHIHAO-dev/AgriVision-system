"""Compatibility entry; implementation: tasks.disease.wheat.prepare."""
if __name__ == "__main__":
    from runpy import run_module
    run_module("ml.agrivision_ml.tasks.disease.wheat.prepare", run_name="__main__")
else:
    from importlib import import_module
    import sys
    sys.modules[__name__] = import_module("ml.agrivision_ml.tasks.disease.wheat.prepare")
