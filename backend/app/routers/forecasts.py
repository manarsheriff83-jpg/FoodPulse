from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..database import get_db
from ..services import forecast_store

router = APIRouter(prefix="/api/forecasts", tags=["Stored forecasts"])


@router.get("")
def list_forecasts(commodity: str | None = None, market: str | None = None,
                   limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    """Forecasts saved by /api/predict/price, most recently requested first."""
    return forecast_store.list_forecasts(db, commodity, market, limit)


@router.get("/accuracy")
def forecast_accuracy(commodity: str | None = None, market: str | None = None, db: Session = Depends(get_db)):
    """Stored forecast months whose real price is now known: error per month, MAE, MAPE and
    how often the real price fell inside the forecast range."""
    return forecast_store.accuracy(db, commodity, market)


@router.get("/{forecast_id}")
def get_forecast(forecast_id: int, db: Session = Depends(get_db)):
    run = forecast_store.get_forecast(db, forecast_id)
    if run is None:
        raise HTTPException(404, "Forecast not found")
    return run


@router.delete("/{forecast_id}", status_code=204)
def delete_forecast(forecast_id: int, db: Session = Depends(get_db)):
    if not forecast_store.delete_forecast(db, forecast_id):
        raise HTTPException(404, "Forecast not found")
