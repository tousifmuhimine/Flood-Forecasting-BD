# 🌊 Flood Forecasting Chatbot for Bangladesh

An AI-powered chatbot that forecasts floods across **Bangladesh** using a combination of **Machine Learning (XGBoost)** and **Large Language Models (LLM)**.  
It can predict flood risks, analyze weather data, validate forecasts with historical records, and hold natural conversations about floods.

---

## 🚀 Features

- 💬 **Interactive Chatbot** built using **LangChain + Ollama + Gemma2:2B**
- 🌦️ **Real-time weather data** fetched from **Visual Crossing API**
- 🧠 **XGBoost model** trained on historical flood and climate data
- 📊 **Data validation** using the original dataset (`dataset.csv`)
- 🗺️ **Localized forecasts** for different regions of **Bangladesh**
- 🔍 **Explainable AI** — chatbot explains its reasoning in plain language

---

## 🧩 Tech Stack

| Component | Technology |
|------------|-------------|
| **Frontend / Interface** | Streamlit or Node.js (customizable) |
| **Backend** | Python + LangChain |
| **LLM** | Gemma2:2B (via Ollama) |
| **ML Model** | XGBoost |
| **Database** | Supabase / CSV dataset |
| **API** | Visual Crossing Weather API |

---

## 📂 Project Structure

📦 FloodForecastingChatbot
┣ 📜 realbot.py # Main chatbot logic (LangChain + ML model)
┣ 📜 requirements.txt # Python dependencies
┣ 📜 dataset.csv # Historical weather & flood data
┣ 📜 station.json # Station codes and coordinates for BD
┣ 📜 finetune.json # LLM finetuning data for flood knowledge
┣ 📜 xgb_flood_forecasting.pkl # Trained XGBoost flood model
┣ 📜 xgb_forecasting_scaler.pkl# Data normalization scaler
┣ 📜 xgb_forecasting_label_encoder.pkl # Label encoder for categories
┣ 📜 chat_history.json #for saving chat
┣ 📜 chat_history.json #for storing thsoe chats
┗ 📜 README.md # You’re reading this 🙂


---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/FloodForecastingChatbot.git
   cd FloodForecastingChatbot
   pip install -r requirements.txt
   ollama pull gemma2:2b
   streamlit run realbot.py

