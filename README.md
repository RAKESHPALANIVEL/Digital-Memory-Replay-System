# AI-Powered Smart City Emergency Intelligence Platform
## Complete Project - A to Z Python Code

---

## WHAT THIS PROJECT DOES
This system automatically:
1. Watches CCTV cameras in real-time
2. Detects emergencies (fire, accident, violence, flood)
3. Predicts future risks using historical data
4. Sends SMS, email, and dashboard alerts
5. Shows everything on a live web dashboard

---

## FOLDER STRUCTURE
```
SmartCity_Emergency_Platform/
│
├── README.md                    ← This file (full explanation)
├── requirements.txt             ← All Python packages needed
├── .env.example                 ← Environment variables template
├── main.py                      ← ENTRY POINT - Run this to start everything
├── config.py                    ← All settings in one place
│
├── modules/
│   ├── data_collection.py       ← Module 1: Camera/data input
│   ├── preprocessing.py         ← Module 2: Clean and prepare data
│   ├── detection.py             ← Module 3: AI emergency detection
│   ├── prediction.py            ← Module 4: Risk prediction ML
│   ├── decision_engine.py       ← Module 5: Decide what action to take
│   └── dashboard.py             ← Module 7: Streamlit web dashboard
│
├── alerts/
│   ├── alert_manager.py         ← Module 6: Coordinates all alerts
│   ├── sms_alert.py             ← SMS via Twilio
│   ├── email_alert.py           ← Email via SMTP
│   └── iot_alert.py             ← Physical buzzer/siren via MQTT
│
├── database/
│   ├── db_manager.py            ← Module 8: Database operations
│   └── models.py                ← Data structure definitions
│
├── utils/
│   ├── logger.py                ← Logging utility
│   ├── helpers.py               ← Common helper functions
│   └── risk_scorer.py           ← Risk score calculator
│
├── models/
│   ├── train_accident.py        ← Train accident prediction model
│   ├── train_flood.py           ← Train flood prediction model
│   └── sample_data_generator.py ← Generate fake training data
│
├── api/
│   └── backend_api.py           ← Module 9: FastAPI REST backend
│
├── tests/
│   └── test_all_modules.py      ← Test every module
│
└── deployment/
    ├── docker-compose.yml        ← Run everything with Docker
    └── Dockerfile                ← Container definition
```

---

## HOW TO RUN

### Step 1: Install packages
```bash
pip install -r requirements.txt
```

### Step 2: Set up environment variables
```bash
cp .env.example .env
# Edit .env with your Twilio/email credentials
```

### Step 3: Generate sample training data and train models
```bash
python models/sample_data_generator.py
python models/train_accident.py
python models/train_flood.py
```

### Step 4: Run the full dashboard
```bash
streamlit run modules/dashboard.py
```

### Step 5: (Optional) Run the API backend separately
```bash
python api/backend_api.py
```

---

## MODULE EXPLANATIONS (Simple English)

| Module | File | What it does |
|--------|------|-------------|
| 1. Data Collection | modules/data_collection.py | Opens camera, reads video frames |
| 2. Preprocessing | modules/preprocessing.py | Cleans and resizes images |
| 3. Detection | modules/detection.py | AI finds fire/accident in image |
| 4. Prediction | modules/prediction.py | Predicts future risk from data |
| 5. Decision Engine | modules/decision_engine.py | Decides alert level and action |
| 6. Alert System | alerts/alert_manager.py | Sends SMS/email/buzzer |
| 7. Dashboard | modules/dashboard.py | Web interface to see everything |
| 8. Database | database/db_manager.py | Saves all incident records |
| 9. Backend API | api/backend_api.py | REST API connecting everything |
