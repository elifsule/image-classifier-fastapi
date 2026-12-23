from fastapi import FastAPI, File, HTTPException, UploadFile

from app.model import predict

app = FastAPI(title="Image Classifier API")


@app.post("/predict")
def classify(file: UploadFile = File(...)):
    try:
        return predict(file.file.read())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
