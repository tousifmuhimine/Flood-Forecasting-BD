import streamlit as st
from dotenv import load_dotenv
import os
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
load_dotenv()

API_KEY = os.getenv("API_KEY")


# Set the base paths for model files
MODEL_PATH = "xgb_flood_forecasting.pkl"
SCALER_PATH = "xgb_forecasting_scaler.pkl"
LABEL_ENCODER_PATH = "xgb_forecasting_label_encoder.pkl"
DISTRICTS_COORDS_PATH = "station.json"
HISTORICAL_DATA_PATH = "dataset.csv"  # Path to your historical data
FINETUNE_QA_PATH = "finetune.json"  # Path to the finetune Q&A JSON file

# Load finetune Q&A data
try:
    with open(FINETUNE_QA_PATH, 'r') as qa_file:
        finetune_qa = json.load(qa_file)
    st.sidebar.success("✅ Finetune Q&A data loaded successfully")
except Exception as e:
    st.warning(f"Error loading finetune Q&A data: {e}")
    finetune_qa = []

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

# Load historical data for validation
try:
    historical_data = pd.read_csv(HISTORICAL_DATA_PATH)
    st.sidebar.success("✅ Historical data loaded successfully")
except Exception as e:
    st.warning(f"Historical data not loaded: {e}")
    historical_data = None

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
    dict: Weather data or None if data cannot be fetched
    """
    url = f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{lat},{lon}/{target_date}/{target_date}?unitGroup=metric&key={API_KEY}&include=days"
    
    try:
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            
            if 'days' in data and len(data['days']) > 0:
                day = data['days'][0]
                
                # Ensure all required fields are present and not None
                solar_radiation = day.get('solarradiation', 0.0) if day.get('solarradiation') is not None else 0.0
                cloud_cover = day.get('cloudcover', 100) if day.get('cloudcover') is not None else 100
                max_solar_radiation = 1000
                
                # Calculate sunshine hours safely
                if isinstance(solar_radiation, (int, float)) and solar_radiation > 0:
                    sunshine_hours = (solar_radiation / max_solar_radiation) * (24 - cloud_cover / 100 * 24)
                else:
                    sunshine_hours = 0
                
                # Adjust rainfall (convert to mm and apply scaling factor)
                rainfall = day.get('precip', 0.0) * 30 if day.get('precip') is not None else 0.0
                
                # Adjust wind speed
                wind_speed = day.get('windspeed', 5.0) / 10 if day.get('windspeed') is not None else 0.5
                
                # Prepare weather data dictionary with defaults
                weather_data = {
                    'Date': day.get('datetime', target_date),
                    'Min_Temp': day.get('tempmin', 20.0) if day.get('tempmin') is not None else 20.0,
                    'Max_Temp': day.get('tempmax', 30.0) if day.get('tempmax') is not None else 30.0,
                    'Rainfall': rainfall,
                    'Wind_Speed': wind_speed,
                    'Relative_Humidity': day.get('humidity', 70.0) if day.get('humidity') is not None else 70.0,
                    'Cloud_Coverage': cloud_cover,
                    'Bright_Sunshine': round(sunshine_hours, 2)
                }
                
                return weather_data
            else:
                st.warning(f"No data available for {target_date}. Using default values.")
                # Return default weather data
                return {
                    'Date': target_date,
                    'Min_Temp': 20.0,
                    'Max_Temp': 30.0,
                    'Rainfall': 0.0,
                    'Wind_Speed': 0.5,
                    'Relative_Humidity': 70.0,
                    'Cloud_Coverage': 100,
                    'Bright_Sunshine': 0.0
                }
        else:
            st.warning(f"API error: {response.status_code} for {target_date}. Using default values.")
            # Return default weather data
            return {
                'Date': target_date,
                'Min_Temp': 20.0,
                'Max_Temp': 30.0,
                'Rainfall': 0.0,
                'Wind_Speed': 0.5,
                'Relative_Humidity': 70.0,
                'Cloud_Coverage': 100,
                'Bright_Sunshine': 0.0
            }
    
    except Exception as e:
        st.error(f"Error in API request for {target_date}: {e}")
        # Return default weather data
        return {
            'Date': target_date,
            'Min_Temp': 20.0,
            'Max_Temp': 30.0,
            'Rainfall': 0.0,
            'Wind_Speed': 0.5,
            'Relative_Humidity': 70.0,
            'Cloud_Coverage': 100,
            'Bright_Sunshine': 0.0
        }

# Function to get historical data for validation
def get_historical_weather_data(district, year, month):
    """
    Get historical weather data from the dataset used to train the model
    
    Parameters:
    district (str): District name
    year (int): Year for historical data
    month (int): Month for historical data
    
    Returns:
    dict: Historical weather data
    """
    if historical_data is None:
        st.error("Historical data not available")
        return None
    
    try:
        # Filter the historical data for the specified district, year, and month
        filtered_data = historical_data[(historical_data['Station_Names'] == district) & 
                                        (historical_data['Year'] == year) & 
                                        (historical_data['Month'] == month)]
        
        if filtered_data.empty:
            st.warning(f"No historical data found for {district} in {month}/{year}")
            return None
            
        # Get the latest entry for that month
        data_entry = filtered_data.iloc[0]
        
        # Create a weather data dictionary similar to the API response format
        weather_data = {
            'Date': f"{year}-{month:02d}-15",  # Use mid-month as reference
            'Min_Temp': data_entry['Min_Temp'],
            'Max_Temp': data_entry['Max_Temp'],
            'Rainfall': data_entry['Rainfall'],
            'Wind_Speed': data_entry.get('Wind_Speed', 5.0),  # Provide default if not in data
            'Relative_Humidity': data_entry['Relative_Humidity'],
            'Cloud_Coverage': data_entry.get('Cloud_Coverage', 50.0),  # Provide default if not in data
            'Bright_Sunshine': data_entry.get('Bright_Sunshine', 6.0)  # Provide default if not in data
        }
        
        # Get lagged data from historical dataset
        lagged_features = {
            'Rainfall_lag_1': data_entry.get('Rainfall_lag_1', 0.0),
            'Rainfall_lag_2': data_entry.get('Rainfall_lag_2', 0.0),
            'Rainfall_lag_3': data_entry.get('Rainfall_lag_3', 0.0),
            'Max_Temp_lag_1': data_entry.get('Max_Temp_lag_1', 0.0),
            'Min_Temp_lag_1': data_entry.get('Min_Temp_lag_1', 0.0),
            'Relative_Humidity_lag_1': data_entry.get('Relative_Humidity_lag_1', 0.0)
        }
        
        return {'weather_data': weather_data, 'lagged_features': lagged_features}
        
    except Exception as e:
        st.error(f"Error retrieving historical data: {e}")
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
    
    # Use default values if any lag data is missing
    default_data = {
        'Rainfall': 0.0,
        'Max_Temp': 30.0,
        'Min_Temp': 20.0,
        'Relative_Humidity': 70.0
    }
    
    if lag1_data is None or lag2_data is None or lag3_data is None:
        st.warning("Some lagged weather data couldn't be fetched. Using default values.")
        lag1_data = lag1_data if lag1_data else default_data
        lag2_data = lag2_data if lag2_data else default_data
        lag3_data = lag3_data if lag3_data else default_data
    
    lagged_features = {
        'Rainfall_lag_1': lag1_data['Rainfall'],
        'Rainfall_lag_2': lag2_data['Rainfall'],
        'Rainfall_lag_3': lag3_data['Rainfall'],
        'Max_Temp_lag_1': lag1_data['Max_Temp'],
        'Min_Temp_lag_1': lag1_data['Min_Temp'],
        'Relative_Humidity_lag_1': lag1_data['Relative_Humidity']
    }
    return lagged_features

# Function to predict flood using the forecasting model
def forecast_flood(district, forecast_date, model, label_encoder, scaler, use_historical=False, historical_year=None, historical_month=None):
    """
    Forecast flood probability for a specific district and date
    
    Parameters:
    district (str): Name of the district
    forecast_date (datetime): Target date for forecast
    model: Trained XGBoost model
    label_encoder: LabelEncoder for district names
    scaler: StandardScaler for features
    use_historical (bool): Whether to use historical data for validation
    historical_year (int): Year of historical data if using validation
    historical_month (int): Month of historical data if using validation
    
    Returns:
    dict: Forecast results
    """
    try:
        if district not in DISTRICT_COORDS:
            st.error(f"District '{district}' not found in available coordinates")
            return None
            
        if use_historical:
            # Get historical data for validation
            historical_data = get_historical_weather_data(district, historical_year, historical_month)
            
            if not historical_data:
                st.error("Historical data could not be retrieved")
                return None
                
            current_data = historical_data['weather_data']
            lagged_data = historical_data['lagged_features']
            forecast_month = historical_month
            
        else:
            # Get current weather data using API
            lat = DISTRICT_COORDS[district]["lat"]
            lon = DISTRICT_COORDS[district]["lon"]
            current_data = fetch_weather_data(lat, lon, forecast_date.strftime("%Y-%m-%d"))
            
            if not current_data or 'Rainfall' not in current_data:
                st.error("Weather data incomplete or could not be fetched. Please try again.")
                return None
                
            # Get lagged data using API
            lagged_data = get_lagged_weather_data(district, forecast_date)
            
            if not lagged_data or any(v is None for v in lagged_data.values()):
                st.error("Lagged weather data incomplete or could not be fetched.")
                return None
                
            forecast_month = forecast_date.month
            
        # Encode the district name
        try:
            encoded_district = label_encoder.transform([district])[0]
        except:
            st.warning(f"District '{district}' not found in label encoder. Using fallback encoding.")
            encoded_district = 0
            
        # Create input data for the model - ensure order matches training
        input_data = pd.DataFrame([{
            'Station_Names': encoded_district,
            'Month': forecast_month,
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
        if use_historical:
            if historical_year is not None and historical_month is not None:
                display_date = datetime(historical_year, historical_month, 15)
            else:
                display_date = datetime.now()
        else:
            display_date = forecast_date
            
        result = {
            'date': display_date,
            'district': district,
            'flood_probability': flood_prob,
            'risk_level': risk_level,
            'risk_symbol': risk_symbol,
            'weather_data': current_data,
            'is_validation': use_historical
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
5. You must answer from the finetune.json if the question asked by user matches a question stored in finetune.json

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
    is_validation = result.get('is_validation', False)
    
    if is_validation:
        message = f"🔍 **Validation Mode: Bangladesh Flood Forecast Results**\n\n"
    else:
        message = f"🌊 **Bangladesh Flood Forecast Results**\n\n"
        
    message += f"**District:** {district}\n"
    message += f"**Forecast Month:** {forecast_date.strftime('%B')}\n\n"
    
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
    
    # Add validation note
    if is_validation:
        message += "\n\n*Note: This forecast was generated using historical data for validation purposes.*"
    
    return message

# Function to check for finetune Q&A match
def check_finetune_qa(question):
    """
    Check if the user's question matches any in finetune.json and return the corresponding answer
    
    Parameters:
    question (str): User's question
    
    Returns:
    str or None: Answer from finetune.json if matched, else None
    """
    question_lower = question.strip().lower()
    for qa in finetune_qa:
        if qa.get('question', '').strip().lower() == question_lower:
            return qa.get('answer', '')
    return None

# Streamlit app setup
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "last_response_time" not in st.session_state:
    st.session_state["last_response_time"] = 0.0
if "forecasting_mode" not in st.session_state:
    st.session_state["forecasting_mode"] = False
if "validation_mode" not in st.session_state:
    st.session_state["validation_mode"] = False
if "forecast_data" not in st.session_state:
    st.session_state["forecast_data"] = {
        "district": None,
        "forecast_month": None,
        "validation_year": None,
        "validation_month": None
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
    st.session_state["validation_mode"] = False
    st.session_state["forecast_data"] = {
        "district": None,
        "forecast_month": None,
        "validation_year": None,
        "validation_month": None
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
    
    # Check if the question matches any in finetune.json
    finetune_answer = check_finetune_qa(question)
    if finetune_answer:
        chat_history.add_entry(question, finetune_answer)
        processing_time = time.time() - start_time
        return finetune_answer, processing_time
    
    # If we're in forecasting mode, handle parameter collection
    if st.session_state["forecasting_mode"]:
        current_stage = st.session_state["forecast_stage"]
        
        # First stage: Ask if this is for validation or normal forecasting
        if current_stage == "forecast_type":
            if any(word in question.lower() for word in ["valid", "validation", "test", "testing", "accuracy"]):
                st.session_state["validation_mode"] = True
                st.session_state["forecast_stage"] = "district"
                response = "I'll help you validate the forecasting model using historical data. Which Bangladesh district would you like to validate for? (e.g., Dhaka, Chittagong, Sylhet, etc.)"
            elif any(word in question.lower() for word in ["normal", "current", "standard", "predict", "forecast"]):
                st.session_state["validation_mode"] = False
                st.session_state["forecast_stage"] = "district"
                response = "I'll help you forecast flood risks for current conditions. Which Bangladesh district would you like to forecast for? (e.g., Dhaka, Chittagong, Sylhet, etc.)"
            else:
                response = "Please specify if you want to use the system for validation testing (to check against historical data from 1948-2013) or for normal forecasting (for current conditions)."
        
        # District selection stage
        elif current_stage == "district":
            # Try to extract district name
            district = None
            for d in BANGLADESH_DISTRICTS:
                if d.lower() in question.lower():
                    district = d
                    break
            
            if district:
                st.session_state["forecast_data"]["district"] = district
                
                if st.session_state["validation_mode"]:
                    st.session_state["forecast_stage"] = "validation_year"
                    response = f"Got it! District: {district}. For validation, please specify a year between 1948 and 2013."
                else:
                    st.session_state["forecast_stage"] = "forecast_month"
                    response = f"Got it! District: {district}. Would you like to forecast for this month or next month? Please specify."
            else:
                response = "I couldn't identify a valid Bangladesh district. Please specify one of the major districts like Dhaka, Chittagong, Sylhet, etc."
        
        # Validation year selection (only for validation mode)
        elif current_stage == "validation_year":
            # Try to extract year from response
            years = [int(s) for s in question.split() if s.isdigit() and 1948 <= int(s) <= 2013]
            
            if years:
                validation_year = years[0]
                st.session_state["forecast_data"]["validation_year"] = validation_year
                st.session_state["forecast_stage"] = "validation_month"
                response = f"Year {validation_year} selected. Now please specify the month (1-12 or month name) for validation."
            else:
                response = "I need a valid year between 1948 and 2013 for historical validation. Please specify a valid year."
        
        # Validation month selection (only for validation mode)
        elif current_stage == "validation_month":
            # Try to extract month from response
            month_names = {
                "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
                "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
                "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
                "oct": 10, "nov": 11, "dec": 12
            }
            
            # Try to find month number in text
            months = [int(s) for s in question.split() if s.isdigit() and 1 <= int(s) <= 12]
            
            # Try to find month name in text
            for word in question.lower().split():
                if word in month_names:
                    months.append(month_names[word])
            
            if months:
                validation_month = months[0]
                st.session_state["forecast_data"]["validation_month"] = validation_month
                
                # Get district and year for validation
                district = st.session_state["forecast_data"]["district"]
                validation_year = st.session_state["forecast_data"]["validation_year"]
                
                # Generate forecast using historical data
                if model and scaler and label_encoder:
                    forecast_result = forecast_flood(
                        district,
                        datetime.now(),  # This is ignored as we're using historical data
                        model, 
                        label_encoder, 
                        scaler,
                        use_historical=True,
                        historical_year=validation_year,
                        historical_month=validation_month
                    )
                    
                    st.session_state["forecast_result"] = forecast_result
                    response = display_forecast_results(forecast_result)
                else:
                    response = "I'm sorry, but the forecasting model isn't properly loaded. Please try again later."
                
                # Reset forecasting mode
                st.session_state["forecasting_mode"] = False
                st.session_state["validation_mode"] = False
            else:
                response = "Please specify a valid month (1-12 or month name like January) for validation."
        
        # Forecast month selection for normal mode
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
                    # Use +15 days to stay within API forecast window
                    forecast_date = current_date + timedelta(days=15)
                    # Ensure date is in the next month
                    if forecast_date.month == current_date.month:
                        # If still in current month, advance to 1st of next month
                        if current_date.month == 12:
                            forecast_date = datetime(current_date.year + 1, 1, 1)
                        else:
                            forecast_date = datetime(current_date.year, current_date.month + 1, 1)
                
                # Generate forecast
                if model and scaler and label_encoder:
                    forecast_result = forecast_flood(district, forecast_date, model, label_encoder, scaler)
                    
                    if forecast_result is None:
                        st.warning("Forecast data unavailable for next month. Using current month data as fallback.")
                        # Fallback to current month
                        forecast_date = current_date
                        forecast_result = forecast_flood(district, forecast_date, model, label_encoder, scaler)
                        if forecast_result is None:
                            response = "I'm sorry, there was an error generating the forecast. Please try again or select a different district."
                        else:
                            st.session_state["forecast_result"] = forecast_result
                            response = display_forecast_results(forecast_result) + "\n\n*Note: Next-month data was unavailable, so this forecast uses current month data.*"
                    else:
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
        st.session_state["forecast_stage"] = "forecast_type"
        response = """I'll help you forecast flood risks in Bangladesh. 

First, is this for validation testing or for normal forecasting (current conditions)?"""
    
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