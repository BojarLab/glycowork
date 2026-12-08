__all__ = ['GlycoDraw']


def __getattr__(name):
    # Everything here loads on first use, so importing any glycowork module loads only what that module needs
    if name == "__version__":  # read when asked for, as importing importlib.metadata took longer than glycowork's own modules
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version("glycowork")
        except PackageNotFoundError:  # a source checkout on sys.path, or a frozen app, has no installed metadata
            return "unknown"
    if name == "GlycoDraw":
        from glycowork.motif.draw import GlycoDraw
        globals()[name] = GlycoDraw
        return GlycoDraw
    if name in {"glycan_data", "motif", "network", "ml"}:
        from importlib import import_module
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
