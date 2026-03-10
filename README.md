## predict_diabetes_ML

### Entrenar y guardar el modelo

Desde la raíz del proyecto:

```powershell
python -m training.train
```

Esto crea el archivo `model/pipeline.joblib`.

### Levantar la API (FastAPI)

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

### Probar la API

- **Healthcheck**: `http://127.0.0.1:8000/health`
- **Docs (Swagger)**: `http://127.0.0.1:8000/docs`

#### Request a `/predict` (PowerShell)

```powershell
$body = @{
  Pregnancies = 6
  Glucose = 148
  BloodPressure = 72
  SkinThickness = 35
  Insulin = 0
  BMI = 33.6
  DiabetesPedigreeFunction = 0.627
  Age = 50
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/predict" `
  -ContentType "application/json" `
  -Body $body
```

#### Request a `/predict` (curl en cmd.exe)

```bat
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"Pregnancies\":6,\"Glucose\":148,\"BloodPressure\":72,\"SkinThickness\":35,\"Insulin\":0,\"BMI\":33.6,\"DiabetesPedigreeFunction\":0.627,\"Age\":50}"
```

