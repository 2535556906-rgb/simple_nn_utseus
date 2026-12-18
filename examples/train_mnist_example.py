"""
Example: Training a neural network on MNIST dataset.

This script demonstrates how to use the simple_nn_utseus package
to build and train a neural network on the MNIST dataset.

Usage:
    python train_mnist_example.py                     # full run (50 epochs)
    python train_mnist_example.py --epochs 2          # quick demo
    python train_mnist_example.py --epochs 2 --max-samples 2000
"""

import argparse

from simple_nn_utseus import (
    load_mnist_from_csv,
    Dense,
    ReLU,
    train_network,
    print_network_architecture,
    set_random_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the simple_nn_utseus network on MNIST.")
    parser.add_argument("--train-csv", default="mnist_train.csv", help="Path to training CSV")
    parser.add_argument("--test-csv", default="mnist_test.csv", help="Path to test CSV")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation fraction")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Limit training samples for a quick demo (0 = use all)",
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Set random seed for reproducibility
    set_random_seed(42)

    # Load MNIST data
    print("Loading MNIST data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        args.train_csv, args.test_csv, val_split=args.val_split
    )

    if args.max_samples and args.max_samples < len(X_train):
        X_train = X_train[: args.max_samples]
        y_train = y_train[: args.max_samples]
        print(f"Using a subset of {len(X_train)} training samples for this run")

    # Build network architecture
    network = [
        Dense(784, 128, learning_rate=0.1),  # Input: 784 (28x28 images)
        ReLU(),
        Dense(128, 64, learning_rate=0.1),
        ReLU(),
        Dense(64, 10, learning_rate=0.1),  # Output: 10 classes (0-9)
    ]

    # Print network structure
    print_network_architecture(network)

    # Train the network
    print("\nStarting training...")
    train_network(
        network=network,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_epochs=args.epochs,
    )

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
