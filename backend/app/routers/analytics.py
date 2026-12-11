from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..database import get_db
from ..services import analytics
from ..services.data import load_economic, load_prices

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


def _df(db, **filters):
    df = load_prices(db, **filters)
    if df.empty:
        raise HTTPException(404, "No data for these filters")
    return df


@router.get("/summary")
def summary(country: str | None = None, db: Session = Depends(get_db)):
    """KPIs for the dashboard: food basket change (1 and 12 months), USD exchange rate, coverage."""
    return analytics.summary(_df(db, country=country), load_economic(db, country))


@router.get("/top-movers")
def top_movers(country: str | None = None, months: int = Query(12, ge=1, le=60),
               limit: int = Query(5, ge=1, le=50), db: Session = Depends(get_db)):
    """Commodities with the biggest price increase / decrease over the last N months
    (each measured up to its own latest price; commodities no longer tracked are excluded)."""
    return analytics.top_movers(_df(db, country=country, with_context=False), months, limit)


@router.get("/volatility")
def volatility(country: str | None = None, commodity: str | None = None,
               group_by: Literal["commodity", "category", "market"] = "commodity",
               db: Session = Depends(get_db)):
    """Price volatility (std. dev. of month-to-month % change), grouped by commodity, category or market."""
    return analytics.volatility(_df(db, country=country, commodity=commodity, with_context=False), group_by)


@router.get("/correlation")
def correlation(country: str = Query(..., description="Correlation needs a single country"),
                commodity: str | None = None,
                window: int = Query(12, ge=1, le=24, description="Months over which changes are measured"),
                db: Session = Depends(get_db)):
    """Correlation between food price changes and the exchange rate (plus inflation and
    weather when the data has them)."""
    return analytics.correlation(_df(db, country=country, commodity=commodity), load_economic(db, country), window)


@router.get("/seasonality")
def seasonality(commodity: str, country: str | None = None, db: Session = Depends(get_db)):
    """Average deviation from the yearly mean, per calendar month."""
    return analytics.seasonality(_df(db, commodity=commodity, country=country, with_context=False))


@router.get("/currency-view")
def currency_view(commodity: str, country: str | None = None, market: str | None = None,
                  db: Session = Depends(get_db)):
    """A commodity's price in local currency vs in USD, both indexed to 100."""
    return analytics.currency_view(_df(db, commodity=commodity, country=country, market=market, with_context=False))


@router.get("/compare-markets")
def compare_markets(commodity: str, country: str | None = None, db: Session = Depends(get_db)):
    """Price of one commodity across markets."""
    return analytics.compare_markets(_df(db, commodity=commodity, country=country, with_context=False))
