from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

API_DIR = Path(__file__).resolve().parent
SRC_DIR = API_DIR.parent

for path in (SRC_DIR, API_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.adaptation import router as adaptation_router
from api.routes.dataset import router as dataset_router
from api.routes.explainability import router as explainability_router
from api.routes.forecast import router as forecast_router
from api.routes.inventory import router as inventory_router
from api.routes.monitoring import router as monitoring_router
from api.routes.system import router as system_router
from api.security import SlidingWindowRateLimiter


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from db.config import init_db

        init_db()
    except Exception:
        pass
    yield


app = FastAPI(
    title="F12 Self-Evolving Retail Forecasting API",
    description="Self-evolving retail demand forecasting API with TimesFM 2.5, Chronos-Bolt, LightGBM Quantiles, ADWIN/PSI adaptation, XAI, and inventory intelligence.",
    version="2.0.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.environ.get("F12_CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(SlidingWindowRateLimiter)


@app.get("/")
def root():
    return {"message": "F12 Self-Evolving Retail Forecasting API is running", "version": "2.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


app.include_router(system_router)
app.include_router(dataset_router)
app.include_router(forecast_router)
app.include_router(inventory_router)
app.include_router(explainability_router)
app.include_router(monitoring_router)
app.include_router(adaptation_router)
