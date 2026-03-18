from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = ''
    waste_text = ''
    error = ''
    if request.method == 'POST':
        # Handle direct home POST if needed, but predict handles it
        return predict()
    return render_template("index.html",
                           prediction_text=prediction_text,
                           waste_text=waste_text,
                           error=error)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Map string days to numbers
        day_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
                   'Friday': 4, 'Saturday': 5, 'Sunday': 6}
        weather_map = {'Sunny': 0, 'Cloudy': 1, 'Rainy': 2, 'Stormy': 3}
        
        day_str = request.form['day'].strip().title()
        day = day_map.get(day_str, -1)
        if day == -1:
            raise ValueError("Invalid day")
            
        weather_str = request.form['weather'].strip().title()
        weather = weather_map.get(weather_str, -1)
        if weather == -1:
            raise ValueError("Invalid weather")
            
        festival = int(request.form['festival'])
        customers = int(request.form['customers'])
        prev_day = int(request.form['prev_day'])
        prev_week = int(request.form['prev_week'])
        
        if customers <= 0:
            raise ValueError("Customers must be >0")
            
        weekend = 1 if day in [5,6] else 0
        demand_lag = prev_day
        demand_trend = prev_day - prev_week

        features = np.array([[day, festival, weather, customers,
                              prev_day, prev_week,
                              weekend, demand_lag, demand_trend]])

        predicted_meals = int(model.predict(features)[0])
        waste = customers - predicted_meals
        waste_percent = (waste / customers) * 100

        return render_template("index.html",
                               prediction_text=f"{predicted_meals}",
                               waste_text=f"{waste} meals ({waste_percent:.1f}%)",
                               error='')
    except Exception as e:
        return render_template("index.html",
                               prediction_text='', 
                               waste_text='',
                               error=f"Error: {str(e)}. Please check inputs.")

if __name__ == "__main__":
    app.run(debug=True, port=5001)