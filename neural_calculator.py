import numpy as np
import re
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import pickle


class NeuralCalculator:
    def __init__(self):
        self.model = MLPRegressor(
            hidden_layer_sizes=(100, 50, 25),
            activation='relu',
            solver='adam',
            max_iter=1000,
            random_state=42
        )
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        
    def parse_expression(self, expression):
        """
        Parse mathematical expressions and extract features
        Supports: +, -, *, /, ^ (for power)
        """
        # First, handle the power operator ^ by splitting carefully
        expr_clean = expression.replace(' ', '')
        
        # Look for ^ operator and handle it separately to avoid splitting issues
        if '^' in expr_clean:
            parts = expr_clean.split('^', 1)  # Split only on first occurrence
            if len(parts) == 2:
                left_operand = float(parts[0])
                right_operand = float(parts[1])
                operator = '^'
            else:
                raise ValueError(f"Cannot parse expression: {expression}")
        else:
            # Split by other operators to extract numbers
            # This regex finds operators while keeping them
            parts = re.split(r'(\+|\-|\*|\/)', expr_clean)
            
            # Filter out empty strings
            parts = [part for part in parts if part != '']
            
            if len(parts) >= 3:  # At least one operator and two operands
                left_operand = float(parts[0])
                operator = parts[1]
                right_operand = float(parts[2])
            else:
                # If it's a single number
                return np.array([float(expr_clean), 0, 0]).reshape(1, -1)
        
        # Create feature vector based on operator and operands
        # Features: [left_operand, right_operand, operator_encoded]
        operator_map = {'+': 0, '-': 1, '*': 2, '/': 3, '^': 4}
        operator_code = operator_map.get(operator, 0)
        
        features = [left_operand, right_operand, operator_code]
        return np.array(features).reshape(1, -1)
    
    def parse_dataset(self, dataset):
        """
        Parse a list of "expression = result" strings
        """
        X = []
        y = []
        
        for line in dataset:
            if '=' in line:
                expr, result = line.split('=', 1)
                expr = expr.strip()
                result = result.strip()
                
                try:
                    features = self.parse_expression(expr)[0]  # Get the feature array
                    result_val = float(result)
                    
                    X.append(features)
                    y.append(result_val)
                except ValueError as e:
                    print(f"Skipping invalid line: {line} - {e}")
                    continue
        
        return np.array(X), np.array(y)
    
    def train(self, dataset):
        """
        Train the neural network on the dataset
        """
        X, y = self.parse_dataset(dataset)
        
        if len(X) == 0:
            raise ValueError("No valid training data found")
        
        # Scale the features
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # Train the model
        self.model.fit(X_scaled, y_scaled)
        self.is_trained = True
        
        print(f"Training completed with {len(X)} examples")
        
    def predict(self, expression):
        """
        Predict the result of an expression
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        features = self.parse_expression(expression)
        features_scaled = self.scaler_X.transform(features)
        
        prediction_scaled = self.model.predict(features_scaled)
        prediction = self.scaler_y.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()
        
        return prediction[0]
    
    def save_model(self, filepath):
        """
        Save the trained model
        """
        model_data = {
            'model': self.model,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'is_trained': self.is_trained
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """
        Load a trained model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler_X = model_data['scaler_X']
        self.scaler_y = model_data['scaler_y']
        self.is_trained = model_data['is_trained']


def main():
    calc = NeuralCalculator()
    
    print("Neural Network Calculator")
    print("Enter your training dataset in the format 'expression = result' (one per line)")
    print("Type 'END' when you're done entering training data")
    print("Example: 2+3=5, 4*5=20, 9^2=81")
    
    dataset = []
    while True:
        line = input("> ").strip()
        if line.upper() == 'END':
            break
        if line:
            dataset.append(line)
    
    if not dataset:
        print("No training data provided. Using sample dataset...")
        dataset = [
            "2+3=5",
            "4*5=20", 
            "10-7=3",
            "15/3=5",
            "2^3=8",
            "9^2=81",
            "3^4=81",
            "5+7=12",
            "8*6=48",
            "100/4=25"
        ]
    
    try:
        calc.train(dataset)
        
        print("\nTraining completed! Now you can ask calculations.")
        print("Type 'quit' to exit")
        
        while True:
            expr = input("\nEnter expression to calculate: ").strip()
            if expr.lower() == 'quit':
                break
            
            try:
                result = calc.predict(expr)
                print(f"Prediction: {expr} = {result:.4f}")
                print(f"Rounded: {expr} = {round(result, 4)}")
            except Exception as e:
                print(f"Error: {e}")
                
    except Exception as e:
        print(f"Training error: {e}")


if __name__ == "__main__":
    main()