# pkgutil-style namespace package (pkg_resources is deprecated/removed)
__path__ = __import__('pkgutil').extend_path(__path__, __name__)
