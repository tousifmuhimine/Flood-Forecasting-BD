import streamlit as st
import time
import pickle
import requests
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from chat_history import ChatHistory
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Page configuration
st.set_page_config(page_title="Bangladesh Flood Forecasting Assistant", page_icon="🌊")
st.title("🌊 Bangladesh Flood Forecasting Assistant")

# Visual Crossing API Key
API_KEY = "6B9B99HFTZA3DT2K7MA6766NM"

# Set the base paths for model files
MODEL_PATH = "xgb_flood_forecasting.pkl"
SCALER_PATH = "xgb_forecasting_scaler.pkl"
LABEL_ENCODER_PATH = "xgb_forecasting_label_encoder.pkl"
DISTRICTS_COORDS_PATH = "station.json"

# Load district coordinates
try:
    with open(DISTRICTS_COORDS_PATH, 'r') as coords_file:
        DISTRICT_COORDS = json.load(coords_file)
except Exception as e:
    st.error(f"Error loading district coordinates: {e}")
    # Fallback with some major districts
    DISTRICT_COORDS = {
        "Dhaka": {"lat": 23.8103, "lon": 90.4125},
        "Chittagong": {"lat": 22.3569, "lon": 91.7832},
        "Khulna": {"lat": 22.8456, "lon": 89.5403},
        "Sylhet": {"lat": 24.8949, "lon": 91.8687},
        "Rajshahi": {"lat": 24.3745, "lon": 88.6042},
        "Barisal": {"lat": 22.7010, "lon": 90.3535},
        "Rangpur": {"lat": 25.7439, "lon": 89.2752},
        "Mymensingh": {"lat": 24.7471, "lon": 90.4203}
    }

# Load the ML model components
try:
    with open(MODEL_PATH, 'rb') as model_file:
        model = pickle.load(model_file)
    with open(SCALER_PATH, 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    with open(LABEL_ENCODER_PATH, 'rb') as le_file:
        label_encoder = pickle.load(le_file)
    st.sidebar.success("✅ Model files loaded successfully")
except Exception as e:
    st.error(f"Error loading model files: {e}")
    model = None
    scaler = None
    label_encoder = None

# Initialize the LLM and chat history
MODEL = "gemma2:2b"
llm = Ollama(model=MODEL)
chat_history = ChatHistory()

# List of Bangladesh districts 
BANGLADESH_DISTRICTS = list(DISTRICT_COORDS.keys())

# Function to fetch weather data from Visual Crossing API
def fetch_weather_data(lat, lon, target_date):
    """
    Fetch weather data from Visual Crossing API for a specific location and date
    
    Parameters:
    lat (float): Latitude
    lon (float): Longitude
    target_date (str): Date in YYYY-MM-DD format
    
    Returns:
    dict: Weather data
    """
    url = f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{lat},{lon}/{target_date}/{target_date}?unitGroup=metric&key={API_KEY}&include=days"
    
    try:
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            
            if 'days' in data and len(data['days']) > 0:
                day = data['days'][0]
                
                # Calculate sunshine hours based on solar radiation and cloud cover
                solar_radiation = day.get('solarradiation', 0.0)
                cloud_cover = day.get('cloudcover', 100)
                max_solar_radiation = 1000
                
                if solar_radiation > 0:
                    sunshine_hours = (solar_radiation / max_solar_radiation) * (24 - cloud_cover / 100 * 24)
                else:
                    sunshine_hours = 0
                
                # Adjust rainfall (convert to mm and apply scaling factor)
                rainfall = day.get('precip', 0.0) * 30
                
                # Adjust wind speed
                wind_speed = day['windspeed'] / 10
                
                # Prepare weather data dictionary
                weather_data = {
                    'Date': day['datetime'],
                    'Min_Temp': day['tempmin'],
                    'Max_Temp': day['tempmax'],
                    'Rainfall': rainfall,
                    'Wind_Speed': wind_speed,
                    'Relative_Humidity': day['humidity'],
                    'Cloud_Coverage': day.get('cloudcover', 0),
                    'Bright_Sunshine': round(sunshine_hours, 2)
                }
                
                return weather_data
            else:
                st.warning(f"No data available for the location on {target_date}.")
                return None
        else:
            st.warning(f"Error fetching weather data: {response.status_code}")
            return None
    
    except Exception as e:
        st.error(f"Error in API request: {e}")
        return None

# Function to get lagged weather data
def get_lagged_weather_data(district, forecast_date):
    """
    Get lagged weather data for forecast features
    
    Parameters:
    district (str): District name
    forecast_date (datetime): Target date for forecast
    
    Returns:
    dict: Lagged weather data for all required features
    """
    lat = DISTRICT_COORDS[district]["lat"]
    lon = DISTRICT_COORDS[district]["lon"]
    
    # Get required lag dates
    lag1_date = (forecast_date - timedelta(days=30)).strftime("%Y-%m-%d")
    lag2_date = (forecast_date - timedelta(days=60)).strftime("%Y-%m-%d")
    lag3_date = (forecast_date - timedelta(days=90)).strftime("%Y-%m-%d")
    
    # Fetch lagged data
    lag1_data = fetch_weather_data(lat, lon, lag1_date)
    lag2_data = fetch_weather_data(lat, lon, lag2_date)
    lag3_data = fetch_weather_data(lat, lon, lag3_date)
    
    if lag1_data and lag2_data and lag3_data:
        lagged_features = {
            'Rainfall_lag_1': lag1_data['Rainfall'],
            'Rainfall_lag_2': lag2_data['Rainfall'],
            'Rainfall_lag_3': lag3_data['Rainfall'],
            'Max_Temp_lag_1': lag1_data['Max_Temp'],
            'Min_Temp_lag_1': lag1_data['Min_Temp'],
            'Relative_Humidity_lag_1': lag1_data['Relative_Humidity']
        }
        return lagged_features
    else:
        return None

# Function to predict flood using the forecasting model
def forecast_flood(district, forecast_date, model, label_encoder, scaler):
    """
    Forecast flood probability for a specific district and date
    
    Parameters:
    district (str): Name of the district
    forecast_date (datetime): Target date for forecast
    model: Trained XGBoost model
    label_encoder: LabelEncoder for district names
    scaler: StandardScaler for features
    
    Returns:
    dict: Forecast results
    """
    try:
        if district not in DISTRICT_COORDS:
            return None
            
        lat = DISTRICT_COORDS[district]["lat"]
        lon = DISTRICT_COORDS[district]["lon"]
        
        # Get current weather data
        current_data = fetch_weather_data(lat, lon, forecast_date.strftime("%Y-%m-%d"))
        
        if not current_data:
            return None
            
        # Get lagged data
        lagged_data = get_lagged_weather_data(district, forecast_date)
        
        if not lagged_data:
            return None
            
        # Encode the district name
        try:
            encoded_district = label_encoder.transform([district])[0]
        except:
            # If the district is not in the label encoder, use fallback encoding
            encoded_district = 0
            
        # Create input data for the model - ensure order matches training
        input_data = pd.DataFrame([{
            'Station_Names': encoded_district,
            'Month': forecast_date.month,
            'Rainfall': current_data['Rainfall'],
            'Max_Temp': current_data['Max_Temp'],
            'Min_Temp': current_data['Min_Temp'],
            'Relative_Humidity': current_data['Relative_Humidity'],
            'Rainfall_lag_1': lagged_data['Rainfall_lag_1'],
            'Rainfall_lag_2': lagged_data['Rainfall_lag_2'],
            'Rainfall_lag_3': lagged_data['Rainfall_lag_3'],
            'Max_Temp_lag_1': lagged_data['Max_Temp_lag_1'],
            'Min_Temp_lag_1': lagged_data['Min_Temp_lag_1'],
            'Relative_Humidity_lag_1': lagged_data['Relative_Humidity_lag_1']
        }])
        
        # Scale the input data
        if scaler:
            scaled_input = scaler.transform(input_data)
        else:
            scaled_input = input_data.values
            
        # Make prediction
        flood_prob = model.predict_proba(scaled_input)[0, 1]  # Assuming binary classification with 1 = flood
        
        # Determine risk level
        if flood_prob > 0.66:
            risk_level = "HIGH"
            risk_symbol = "🔴"
        elif flood_prob > 0.33:
            risk_level = "MEDIUM"
            risk_symbol = "🟠"
        else:
            risk_level = "LOW"
            risk_symbol = "🟢"
            
        # Prepare result dictionary
        result = {
            'date': forecast_date,
            'district': district,
            'flood_probability': flood_prob,
            'risk_level': risk_level,
            'risk_symbol': risk_symbol,
            'weather_data': current_data
        }
        
        return result
        
    except Exception as e:
        import traceback
        st.error(f"Error making forecast: {e}")
        st.error(traceback.format_exc())
        return None

# Define a prompt template for the LLM
template = """
You are a helpful AI assistant specializing in weather and flood forecasting specifically for Bangladesh. Your responses should be:
1. Natural and conversational for general questions
2. Informative but concise for weather-related questions in Bangladesh
3. Professional when discussing flood risks and forecasts for Bangladesh districts
4. Always assume the user is asking about Bangladesh weather and floods - this is a Bangladesh-specific flood forecasting system

Here are examples of good responses:
- If someone says "Hello" or "Hi": Respond with a friendly greeting like "Hello! How can I help you with flood forecasting in Bangladesh today?"
- If someone asks about forecasting: Guide them to specify which Bangladesh district they need forecasting for
- If someone asks about the weather: Provide a brief, informative response about Bangladesh weather patterns
- Always remember this is ONLY for Bangladesh districts

Recent History (if relevant):
{recent_history}

Question: {question}

Your response:
"""

prompt_template = PromptTemplate.from_template(template)

# Function to get recommendations based on risk level
def get_bangladesh_flood_recommendations(risk_level):
    if risk_level == "HIGH":
        return [
            "🚨 Consider evacuation plans immediately",
            "🏠 Move to higher ground if in low-lying areas",
            "🌾 Harvest crops early if possible",
            "📻 Monitor Bangladesh Meteorological Department alerts",
            "💧 Store clean drinking water as supply may be contaminated"
        ]
    elif risk_level == "MEDIUM":
        return [
            "⚠️ Prepare emergency supplies and food",
            "📱 Stay informed through local weather updates",
            "📝 Know your nearest flood shelter",
            "🚣 Consider having boats or flotation devices ready",
            "🧪 Keep water purification tablets on hand"
        ]
    else:  # LOW
        return [
            "✓ Continue normal activities with caution",
            "👁️ Keep monitoring weather updates from BMD",
            "🔍 Check drainage systems around your home",
            "📋 Review your emergency plan just in case"
        ]

# Function to format forecast results
def display_forecast_results(result):
    if not result:
        return "I couldn't generate a forecast with the provided information. Please try again."
    
    forecast_date = result['date']
    district = result['district']
    prob = result['flood_probability']
    risk_level = result['risk_level']
    symbol = result['risk_symbol']
    weather = result['weather_data']
    
    message = f"🌊 **Bangladesh Flood Forecast Results**\n\n"
    message += f"**District:** {district}\n"
    message += f"**Forecast Date:** {forecast_date.strftime('%B %d, %Y')}\n\n"
    
    message += f"### Flood Risk: {risk_level} {symbol} ({prob:.1%})\n\n"
    
    # Show environmental conditions
    message += "**Environmental Conditions:**\n"
    message += f"* Temperature: {weather['Min_Temp']:.1f}°C to {weather['Max_Temp']:.1f}°C\n"
    message += f"* Rainfall: {weather['Rainfall']:.1f} mm\n"
    message += f"* Relative Humidity: {weather['Relative_Humidity']:.1f}%\n"
    message += f"* Wind Speed: {weather['Wind_Speed']:.1f} km/h\n"
    message += f"* Cloud Coverage: {weather['Cloud_Coverage']:.1f}%\n"
    message += f"* Bright Sunshine: {weather['Bright_Sunshine']:.1f} hours\n\n"
    
    # Add recommendations
    message += "**Recommendations:**\n"
    recommendations = get_bangladesh_flood_recommendations(risk_level)
    for rec in recommendations:
        message += f"* {rec}\n"
    
    return message

# Streamlit app setup
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "last_response_time" not in st.session_state:
    st.session_state["last_response_time"] = 0.0
if "forecasting_mode" not in st.session_state:
    st.session_state["forecasting_mode"] = False
if "forecast_data" not in st.session_state:
    st.session_state["forecast_data"] = {
        "district": None,
        "forecast_month": None
    }
if "forecast_stage" not in st.session_state:
    st.session_state["forecast_stage"] = None
if "forecast_result" not in st.session_state:
    st.session_state["forecast_result"] = None

# Add current date/time to sidebar
current_datetime = datetime.now()
st.sidebar.write(f"**Current Date/Time:**")
st.sidebar.write(current_datetime.strftime("%B %d, %Y %H:%M:%S"))

# Display model in sidebar
st.sidebar.write("**LLM Model:**", MODEL)

# Function to clear chat history
def clear_chat_history():
    st.session_state["messages"] = []
    chat_history.clear_history()
    st.session_state["forecasting_mode"] = False
    st.session_state["forecast_data"] = {
        "district": None,
        "forecast_month": None
    }
    st.session_state["forecast_stage"] = None
    st.session_state["forecast_result"] = None

# Button to clear chat history
if st.sidebar.button("Clear Chat History"):
    clear_chat_history()

# Function to check if user wants flood forecasting
def needs_flood_forecast(question):
    keywords = ["flood forecast", "forecast flood", "predict flood", "flood prediction",
                "future flood", "flood risk", "will it flood", "predict flooding", "flood probability",
                "can you forecast"]
    return any(word in question.lower() for word in keywords)

# Function to get chatbot response
def get_response(question):
    start_time = time.time()
    
    # If we're in forecasting mode, handle parameter collection
    if st.session_state["forecasting_mode"]:
        current_stage = st.session_state["forecast_stage"]
        
        if current_stage == "district":
            # Try to extract district name
            district = None
            for d in BANGLADESH_DISTRICTS:
                if d.lower() in question.lower():
                    district = d
                    break
            
            if district:
                st.session_state["forecast_data"]["district"] = district
                st.session_state["forecast_stage"] = "forecast_month"
                response = f"Got it! District: {district}. Would you like to forecast for this month or next month? Please specify."
            else:
                response = "I couldn't identify a valid Bangladesh district. Please specify one of the major districts like Dhaka, Chittagong, Sylhet, etc."
        
        elif current_stage == "forecast_month":
            # Try to determine if user wants current or next month
            forecast_month = None
            if any(word in question.lower() for word in ["current", "this", "present"]):
                forecast_month = "current"
            elif any(word in question.lower() for word in ["next", "following", "upcoming"]):
                forecast_month = "next"
            
            if forecast_month:
                st.session_state["forecast_data"]["forecast_month"] = forecast_month
                
                # Get district
                district = st.session_state["forecast_data"]["district"]
                
                # Set forecast date based on selection
                current_date = datetime.now()
                if forecast_month == "current":
                    forecast_date = current_date
                else:  # next month
                    # For next month prediction, advance date by 15 days for API data
                    forecast_date = current_date + timedelta(days=15)
                    if forecast_date.month != current_date.month:
                        # If we've crossed into the next month already, use the 1st
                        forecast_date = datetime(forecast_date.year, forecast_date.month, 1)
                
                # Generate forecast
                if model and scaler and label_encoder:
                    forecast_result = forecast_flood(district, forecast_date, model, label_encoder, scaler)
                    st.session_state["forecast_result"] = forecast_result
                    response = display_forecast_results(forecast_result)
                else:
                    response = "I'm sorry, but the forecasting model isn't properly loaded. Please try again later."
                
                # Reset forecasting mode
                st.session_state["forecasting_mode"] = False
            else:
                response = "Please specify if you want a forecast for this month or next month."
    
    # If we're not in forecasting mode, check if the user wants a forecast
    elif needs_flood_forecast(question):
        # Start forecasting mode
        st.session_state["forecasting_mode"] = True
        st.session_state["forecast_stage"] = "district"
        response = """I'll help you forecast flood risks in Bangladesh. 

First, which Bangladesh district would you like to forecast for? (e.g., Dhaka, Chittagong, Sylhet, etc.)"""
    
    # Handle normal conversation
    else:
        recent_history = "\n".join([f"Q: {entry['question']}\nA: {entry['answer']}" for entry in chat_history.get_history()])
        formatted_prompt = prompt_template.format(recent_history=recent_history, question=question)
        
        response = llm.invoke(formatted_prompt)
        chat_history.add_entry(question, response)
    
    processing_time = time.time() - start_time
    return response, processing_time

# Display chat history
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Check for new user input
if prompt := st.chat_input("Ask about Bangladesh weather or request a flood forecast!"):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    response, processing_time = get_response(prompt)
    st.session_state["messages"].append({"role": "assistant", "content": response})
    st.session_state["last_response_time"] = processing_time
    
    with st.chat_message("assistant"):
        st.markdown(response)

# Update sidebar with response time
if st.session_state["last_response_time"]:
    st.sidebar.write(f"Response time: {st.session_state['last_response_time']:.2f} seconds")