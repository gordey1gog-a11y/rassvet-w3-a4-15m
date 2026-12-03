from importlib import import_module

def compute(family,frame):
    if not family.isidentifier() or not family.isupper():raise ValueError('invalid family')
    return import_module('.'+family,__name__).compute(frame)
