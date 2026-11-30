__version__ = '0.7.2'
try:
    from regularsmooth import *
except ImportError:
    from .regularsmooth import *
