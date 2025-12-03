# Neural Network Calculator

This is a neural network-based calculator that learns from examples of mathematical expressions and their results. It can predict the results of new expressions based on the patterns it learned from the training data.

## Features

- Supports basic mathematical operations: addition (+), subtraction (-), multiplication (*), division (/), and exponentiation (^)
- Uses a neural network (MLP Regressor) to learn from example expressions
- Can predict results for new expressions it hasn't seen before
- Handles dataset in the format "expression = result" (e.g., "2+3=5")

## Requirements

- Python 3.7+
- numpy
- scikit-learn
- joblib

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Direct Usage with Interactive Input

```bash
python neural_calculator.py
```

This will prompt you to enter training data in the format "expression = result", one per line. Type 'END' when you're done. Then you can ask calculations by entering expressions.

### 2. Using the Demo Script

```bash
python demo.py
```

This loads a sample dataset and demonstrates the calculator's functionality.

### 3. Using as a Module

```python
from neural_calculator import NeuralCalculator

# Create calculator instance
calc = NeuralCalculator()

# Train with your dataset
dataset = [
    "2+3=5",
    "4*5=20", 
    "10-7=3",
    "15/3=5",
    "2^3=8",
    "9^2=81"
]

calc.train(dataset)

# Make predictions
result = calc.predict("9^3")
print(f"9^3 = {result}")
```

## Dataset Format

Training data should be in the format:
```
expression = result
```

Examples:
- `2+3=5`
- `4*5=20`
- `10-7=3`
- `15/3=5`
- `2^3=8` (using ^ for exponentiation)

## Supported Operations

- Addition: `+`
- Subtraction: `-`
- Multiplication: `*`
- Division: `/`
- Exponentiation: `^`

## How It Works

The calculator converts mathematical expressions into numerical features:
- Left operand
- Right operand  
- Operator type (encoded as a number)

These features are fed into a neural network that learns the mapping from expressions to results.

## Example

Training dataset:
```
2+3=5
4*5=20
9^2=81
```

Query: `9^3`
Prediction: The neural network will try to predict the result based on learned patterns.