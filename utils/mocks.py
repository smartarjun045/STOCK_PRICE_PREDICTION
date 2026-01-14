import sys
from unittest.mock import MagicMock

# Mock tensorflow and its submodules
tf = MagicMock()
tf.__version__ = '2.15.0'

# Mock keras structures
class MockModel:
    def __init__(self, *args, **kwargs): pass
    def add(self, *args, **kwargs): pass
    def compile(self, *args, **kwargs): pass
    def fit(self, *args, **kwargs): 
        history = MagicMock()
        history.history = {'loss': [0.1], 'val_loss': [0.1], 'mae': [0.1]}
        return history
    def predict(self, *args, **kwargs):
        import numpy as np
        # Return dummy prediction based on input shape if possible
        if args and isinstance(args[0], np.ndarray):
            return np.zeros((len(args[0]), 1))
        return np.zeros((1, 1))
    def save(self, *args, **kwargs): pass

tf.keras.models.Sequential = MockModel
tf.keras.models.load_model = lambda *args, **kwargs: MockModel()
tf.keras.layers.LSTM = MagicMock()
tf.keras.layers.Dense = MagicMock()
tf.keras.layers.Dropout = MagicMock()
tf.keras.layers.GRU = MagicMock()
tf.keras.layers.Bidirectional = MagicMock()
tf.keras.optimizers.Adam = MagicMock()
tf.keras.callbacks.EarlyStopping = MagicMock()
tf.keras.callbacks.ModelCheckpoint = MagicMock()
tf.keras.callbacks.ReduceLROnPlateau = MagicMock()

sys.modules['tensorflow'] = tf
sys.modules['tensorflow.keras'] = tf.keras
sys.modules['tensorflow.keras.models'] = tf.keras.models
sys.modules['tensorflow.keras.layers'] = tf.keras.layers
sys.modules['tensorflow.keras.optimizers'] = tf.keras.optimizers
sys.modules['tensorflow.keras.callbacks'] = tf.keras.callbacks

# Also mock transformers and spacy if they cause issues
sys.modules['transformers'] = MagicMock()
sys.modules['spacy'] = MagicMock()

print("Mocks initialized for tensorflow, transformers, and spacy")
