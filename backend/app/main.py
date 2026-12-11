import logging
import os
from contextlib import asynccontextmanager

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402

from .config import settings  # noqa: E402
from .database import Base, engine  # noqa: E402
from .ml.registry import registry  # noqa: E402
from .routers import analytics, forecasts, meta, predictions, prices  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    registry.load(settings.models_dir)
    yield


app = FastAPI(
    title="FoodPulse API",
    description="Food market analysis and price forecasting platform",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

for r in (meta.router, prices.router, analytics.router, predictions.router, forecasts.router):
    app.include_router(r)


@app.get("/", include_in_schema=False)
def root():
    # The user interface is the Streamlit app (frontend/); the API root opens its docs.
    return RedirectResponse("/docs")
