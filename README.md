# simple_nn_utseus

A simple, educational neural network library implemented from scratch in NumPy.

## Installation

```bash
pip install -e .
```

For development (tests, formatting, coverage):

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from simple_nn_utseus import (
    Dense, ReLU, load_mnist_from_csv, train_network,
    print_network_architecture, set_random_seed,
)

set_random_seed(42)

X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
    "mnist_train.csv", "mnist_test.csv", val_split=0.1
)

network = [
    Dense(784, 128, learning_rate=0.1),
    ReLU(),
    Dense(128, 64, learning_rate=0.1),
    ReLU(),
    Dense(64, 10, learning_rate=0.1),
]

print_network_architecture(network)
train_network(network, X_train, y_train, X_val, y_val, num_epochs=50)
```

## Package layout

```
simple_nn_utseus/
├── data/       # load_mnist_from_csv, internal preprocessing
├── layers/     # Layer, Dense, ReLU, Sigmoid, internal utils
├── losses/     # softmax_crossentropy_with_logits, softmax
├── training/   # forward, predict, train, train_network, internal metrics
└── utils/      # set_random_seed, print_network_architecture
```

Modules prefixed with `_` (`data/_preprocessing.py`, `layers/_utils.py`,
`training/_metrics.py`) are internal and not exported by the subpackage
`__init__.py` files. Public API is re-exported at the top level and listed in
`__all__`.

## Imports

```python
# top-level (recommended)
from simple_nn_utseus import Dense, ReLU, load_mnist_from_csv

# subpackage
from simple_nn_utseus.layers import Dense, ReLU
from simple_nn_utseus.data import load_mnist_from_csv

# specific module
from simple_nn_utseus.layers.dense import Dense
```

## Testing

```bash
pytest tests/
```

## Example

```bash
cd examples
python train_mnist_example.py
```

## License

MIT
