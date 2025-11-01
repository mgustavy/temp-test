from flask import Flask, request, jsonify
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)

# Load the model and encoders
with open('model.pkl', 'rb') as f:
    model, encoders = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create a dictionary with default values
        default_values = {
            'price': 0.0,
            'category': '',
            'brand': '',
            'gender': '',
            'country': '',
            'mean_product_avg': 0.0,
            'count_product_avg': 0,
            'mean_customer_avg': 0.0,
            'count_customer_avg': 0
        }
        
        # Update with provided values
        input_data = {**default_values, **data}
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical columns
        categorical_mappings = {
            'category': encoders['category'],
            'brand': encoders['brand'],
            'gender': encoders['gender'],
            'country': encoders['country']
        }
        
        for col, encoder in categorical_mappings.items():
            if input_df[col].iloc[0] != '':
                input_df[f'{col}_encoded'] = encoder.transform(input_df[col])
            else:
                input_df[f'{col}_encoded'] = 0
        
        # Prepare features in the same order as training
        features = ['price', 'category_encoded', 'brand_encoded', 'gender_encoded',
                   'country_encoded', 'mean_product_avg', 'count_product_avg',
                   'mean_customer_avg', 'count_customer_avg']
        
        # Make prediction
        prediction = model.predict(input_df[features])
        return jsonify({'prediction': float(prediction[0])})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(port=5001, debug=True)