# 🌀 Cyclone Prediction AI

A machine learning-powered application that predicts the future track of tropical cyclones and provides real-time weather insights using LSTM deep learning models.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)
![Next.js](https://img.shields.io/badge/Next.js-16.0-black.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

- **🎯 Track Prediction:** Uses LSTM (Long Short-Term Memory) deep learning to forecast cyclone paths based on historical tracks
- **🌡️ Live Weather Integration:** Real-time wind, pressure, and temperature data via OpenWeatherMap API
- **🗺️ Interactive Dashboard:** Modern Next.js web interface with dynamic maps using React Leaflet
- **📊 Risk Assessment:** Identifies high-risk areas based on predicted intensity and proximity
- **🐳 Docker Support:** Fully containerized for easy deployment
- **🔄 CI/CD Pipeline:** Automated testing and deployment with GitHub Actions

## 🛠️ Tech Stack

### Backend
- **FastAPI** - High-performance Python web framework
- **TensorFlow/Keras** - Deep learning model training and inference
- **Scikit-learn** - Data preprocessing and feature scaling
- **Python-dotenv** - Environment variable management

### Frontend
- **Next.js 16** - React framework with server-side rendering
- **Tailwind CSS** - Utility-first CSS framework
- **React Leaflet** - Interactive map visualization
- **TypeScript** - Type-safe JavaScript

### Data
- **IBTrACS** - Historical cyclone track database (700k+ records)
- **OpenWeatherMap API** - Real-time weather data

## 📁 Project Structure

```
cyclone-prediction/
├── backend/                    # FastAPI application
│   ├── main.py                # API endpoints
│   ├── predict.py             # ML inference logic
│   ├── schemas.py             # Pydantic models
│   ├── weather_service.py     # OpenWeatherMap integration
│   └── Dockerfile             # Backend container config
├── frontend/                   # Next.js application
│   ├── app/                   # App router pages
│   ├── components/            # React components
│   │   └── Map.tsx           # Leaflet map component
│   └── Dockerfile             # Frontend container config
├── src/                       # Data pipeline & training
│   ├── data_loader.py         # Download IBTrACS data
│   ├── preprocess.py          # Feature engineering
│   └── train.py               # LSTM model training
├── data/                      # Datasets (gitignored)
├── models/                    # Trained models (gitignored)
├── .github/workflows/         # CI/CD pipeline
├── docker-compose.yml         # Multi-container orchestration
├── requirements.txt           # Python dependencies
└── .env.example              # Environment variables template
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Node.js 18+
- Docker (optional)

### 1️⃣ Backend Setup

```bash
# Clone the repository
git clone https://github.com/deathvadeR-afk/Cyclone_prediction.git
cd Cyclone_prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OpenWeatherMap API key

# Run data pipeline (first time only)
python src/data_loader.py      # Downloads ~700k cyclone records
python src/preprocess.py       # Creates training sequences
python src/train.py            # Trains LSTM model (~20 epochs)

# Start backend server
uvicorn backend.main:app --reload
```

Backend will be available at `http://localhost:8000`

### 2️⃣ Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Frontend will be available at `http://localhost:3000`

## 🐳 Docker Deployment

### Using Docker Compose (Recommended)

```bash
# Build and run all services
docker-compose up --build

# Run in detached mode
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

Services:
- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000`
- API Docs: `http://localhost:8000/docs`

## 📡 API Endpoints

### `POST /predict`
Predicts future cyclone track points.

**Request:**
```json
{
  "sequence": [
    {"lat": 15.0, "lon": -50.0, "wind": 40, "pressure": 1005},
    {"lat": 15.5, "lon": -50.5, "wind": 45, "pressure": 1002},
    ...
  ]
}
```

**Response:**
```json
{
  "predicted_track": [
    {"lat": 16.2, "lon": -51.3, "wind": 50, "pressure": 998},
    {"lat": 16.8, "lon": -52.1, "wind": 55, "pressure": 995},
    ...
  ]
}
```

### `GET /live-weather?lat={lat}&lon={lon}`
Fetches current weather conditions.

**Response:**
```json
{
  "wind": 45.2,
  "pressure": 1002,
  "temp": 26.5,
  "description": "moderate rain"
}
```

## 🧠 Model Architecture

```
Input: (batch, 10, 4)  # 10 time steps, 4 features (lat, lon, wind, pressure)
    ↓
LSTM(64 units, return_sequences=True)
    ↓
Dropout(0.2)
    ↓
LSTM(32 units)
    ↓
Dropout(0.2)
    ↓
Dense(16, activation='relu')
    ↓
Dense(2)  # Output: (lat, lon)
```

**Training:**
- Dataset: 458k training sequences, 114k test sequences
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam
- Metrics: Mean Absolute Error (MAE)

## 🌍 Deployment Options

### Free Tier Platforms

1. **Railway** (Recommended)
   - Full-stack deployment
   - 500 hours/month free
   - Automatic Docker support

2. **Render**
   - 750 hours/month per service
   - Free PostgreSQL
   - Auto-deploy from GitHub

3. **Vercel (Frontend) + Render (Backend)**
   - Vercel: Unlimited bandwidth
   - Best for Next.js apps

## 🔐 Environment Variables

Create a `.env` file in the project root:

```env
OPENWEATHER_API_KEY=your_api_key_here
```

Get your free API key at [OpenWeatherMap](https://openweathermap.org/api)

## 🧪 Testing

```bash
# Backend tests
pytest

# Frontend tests
cd frontend
npm test
```

## 📊 Performance

- **Model Accuracy:** Low MAE on validation set
- **Prediction Speed:** ~50ms per request
- **Data Processing:** Handles 700k+ records efficiently
- **API Response Time:** <100ms average

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **IBTrACS** - NOAA's International Best Track Archive for Climate Stewardship
- **OpenWeatherMap** - Real-time weather data API
- **TensorFlow** - Deep learning framework
- **Next.js** - React framework

## 📧 Contact

**Developer:** deathvadeR-afk  
**Repository:** [github.com/deathvadeR-afk/Cyclone_prediction](https://github.com/deathvadeR-afk/Cyclone_prediction)

---

⭐ **Star this repo if you find it helpful!**
