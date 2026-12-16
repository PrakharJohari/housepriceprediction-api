import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="California House Price Prediction API")

model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")


class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of neighbourhood")
    HouseAge: float = Field(ge=0, description="Average age of houses in the block")
    AveRooms: float = Field(gt=0, description="Average rooms per house")
    AveBedrms: float = Field(gt=0, description="Average bedrooms per house")
    Population: float = Field(gt=0, description="Total population of the block")
    AveOccup: float = Field(gt=0, description="Average people per house")
    Latitude: float = Field(ge=32, le=42, description="Latitude")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude")


@app.get("/")
def home():
    return {
        "message": "California house prediction API",
        "status": "running",
        "endpoint": "send POST request to /predict",
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "model": type(model).__name__,
        "features": features,
    }


@app.post("/predict")
def predict(house: HouseFeatures):
    try:
        input_data = pd.DataFrame([house.model_dump()])[features]
        predicted = model.predict(input_data)[0]
        price_usd = predicted * 100000

        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_usd": float(price_usd),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file only")

    contents = await file.read()

    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the CSV file")

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file has no data rows")

    missing_columns = [col for col in features if col not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"These columns are missing from your file: {missing_columns}",
        )

    try:
        predictions = model.predict(df[features])
        df["predicted_price_usd"] = (predictions * 100000).round(0)

        output = df.to_csv(index=False)

        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")