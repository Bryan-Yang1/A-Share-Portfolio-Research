"""V1 research package. Importing it does not read data, train models or run portfolios."""
from .config import default_config, validate_config

__version__ = '1.2.0'
__all__ = ['default_config', 'validate_config']
