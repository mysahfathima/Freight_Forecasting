# Intelligent Freight Forecasting

An interactive Streamlit application for forecasting weekly cargo demand and supporting freight chartering and procurement decisions.

## Features

- Synthetic freight data or CSV uploads
- Chronological train/test evaluation
- Linear, Ridge, Random Forest, Gradient Boosting, voting, and stacking models
- Route-level 4- to 52-week forecasts
- Scenario analysis for conflicts, pandemics, strikes, sanctions, and other disruptions
- 95% forecast ranges
- Chartering and procurement guidance
- Downloadable forecast CSV

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux

## Setup

From the project directory:

```powershell
cd freight_forecast
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If virtual-environment activation is blocked in PowerShell, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Run

```powershell
cd freight_forecast
streamlit run app.py
```

Open `http://localhost:8501` if Streamlit does not open it automatically.

## CSV Format

The application accepts uploads containing the following columns:

| Column | Required | Description |
|---|---:|---|
| `date` | Yes | Weekly observation date |
| `route` | Yes | Shipping route name |
| `freight_rate` | Yes | Freight rate |
| `vessel_availability` | Yes | Available vessel capacity |
| `cargo_demand` | Yes | Target cargo demand |
| `fuel_price` | No | Fuel price; defaults to 70 |
| `disruption_index` | No | Disruption level from 0 to 1; defaults to 0 |

Example:

```csv
date,route,freight_rate,vessel_availability,cargo_demand,fuel_price,disruption_index
2025-01-05,Australia-China,38.5,105.2,218.4,82.1,0.0
2025-01-12,Australia-China,39.1,102.8,224.7,83.4,0.0
```

## Project Structure

```text
freight_forecast/
├── app.py
├── requirements.txt
└── src/
    ├── __init__.py
    ├── data.py
    ├── events.py
    └── models.py
```

## How It Works

The app preprocesses historical data, creates seasonal and route features, trains multiple regression models, and evaluates them on the most recent test records. Forecast factors are taken from the recent history and can be adjusted in the interface.

Disruption presets modify freight rates, vessel availability, fuel prices, and disruption levels during a selected future period. The forecast uncertainty band widens while the event is active.
