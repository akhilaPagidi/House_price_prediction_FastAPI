from fastapi import FastAPI
from pydantic import BaseModel,Field
import numpy as np
import joblib

app = FastAPI(title="California Housing Price Prediction API", description="An API to predict California housing prices using a trained KNN model.")
model = joblib.load('trained_model_housing.joblib')

class HousingData(BaseModel):
    MedInc: float = Field(gt=0)
    HouseAge: float = Field(gt=0)
    AveRooms: float = Field(gt=0)   
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-124, le=-114)

@app.get("/")
def home():
    return {"message": "Welcome to the California Housing Price Prediction API!"}

@app.post("/predict")
def predict(data: HousingData):
    # Convert the input data to a numpy array and reshape it for prediction
    input_data = np.array([[data.MedInc, data.HouseAge,data.AveRooms,
                            data.AveBedrms,data.Population, data.AveOccup,
                        data.Latitude, data.Longitude]])
    
    # Make a prediction using the trained model
    prediction = model.predict(input_data)
    
    # Return the predicted price
    return {"predicted_price": prediction[0]}