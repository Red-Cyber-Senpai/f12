"""FastAPI application entrypoint serving F12 artifacts over /api/v1."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.inventory import router as inventory_router
from src.api.routes.v1 import router as v1_router

app = FastAPI(
    title="F12 Retail Demand Forecasting API",
    version="1.0.0",
    description="Storage-backed API serving C1-C8 forecasting, explainability, and adaptation artifacts.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(v1_router)
app.include_router(inventory_router)
