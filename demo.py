from neural_calculator import NeuralCalculator

def load_dataset_from_file(filepath):
    """Load dataset from a text file"""
    dataset = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if line and not line.startswith('#'):
                dataset.append(line)
    return dataset

def main():
    calc = NeuralCalculator()
    
    print("Neural Network Calculator Demo")
    print("=" * 40)
    
    # Load sample dataset
    print("Loading sample dataset...")
    dataset = load_dataset_from_file('sample_dataset.txt')
    
    print(f"Loaded {len(dataset)} training examples")
    print("Training the neural network...")
    
    # Train the calculator
    calc.train(dataset)
    
    print("\nDemo Predictions:")
    print("-" * 20)
    
    # Test some predictions
    test_expressions = ["9^3", "2+2", "5*6", "100/5", "7^2"]
    
    for expr in test_expressions:
        try:
            result = calc.predict(expr)
            print(f"{expr} = {result:.4f} (rounded: {round(result, 4)})")
        except Exception as e:
            print(f"Error predicting {expr}: {e}")
    
    print("\nInteractive mode:")
    print("Enter expressions to calculate (type 'quit' to exit)")
    
    while True:
        expr = input("\n> ").strip()
        if expr.lower() == 'quit':
            break
        if expr:
            try:
                result = calc.predict(expr)
                print(f"{expr} = {result:.4f} (rounded: {round(result, 4)})")
            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    main()