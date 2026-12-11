"""Database schema (SQLAlchemy ORM). Works on PostgreSQL and SQLite."""
from datetime import date, datetime, timezone

from sqlalchemy import Date, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class Country(Base):
    __tablename__ = "countries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    iso3: Mapped[str | None] = mapped_column(String(3))
    currency: Mapped[str | None] = mapped_column(String(10))

    markets: Mapped[list["Market"]] = relationship(back_populates="country")


class Market(Base):
    __tablename__ = "markets"
    __table_args__ = (UniqueConstraint("name", "country_id", name="uq_market_country"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(150))
    admin1: Mapped[str | None] = mapped_column(String(150))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    country_id: Mapped[int] = mapped_column(ForeignKey("countries.id", ondelete="CASCADE"), index=True)

    country: Mapped[Country] = relationship(back_populates="markets")


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)

    commodities: Mapped[list["Commodity"]] = relationship(back_populates="category")


class Commodity(Base):
    __tablename__ = "commodities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(150), unique=True, index=True)
    unit: Mapped[str | None] = mapped_column(String(30))
    category_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id", ondelete="SET NULL"))

    category: Mapped[Category | None] = relationship(back_populates="commodities")


class Price(Base):
    """Fact table: one price observation per commodity, market, month and price type."""

    __tablename__ = "prices"
    __table_args__ = (
        UniqueConstraint("commodity_id", "market_id", "date", "price_type", name="uq_price_obs"),
        Index("ix_price_lookup", "commodity_id", "market_id", "date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    commodity_id: Mapped[int] = mapped_column(ForeignKey("commodities.id", ondelete="CASCADE"))
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id", ondelete="CASCADE"), index=True)
    date: Mapped[date] = mapped_column(Date, index=True)
    price: Mapped[float] = mapped_column(Float)
    usd_price: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str | None] = mapped_column(String(10))
    price_type: Mapped[str] = mapped_column(String(30), default="Retail")

    commodity: Mapped[Commodity] = relationship()
    market: Mapped[Market] = relationship()


class EconomicIndicator(Base):
    __tablename__ = "economic_indicators"
    __table_args__ = (UniqueConstraint("country_id", "date", name="uq_econ_country_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    country_id: Mapped[int] = mapped_column(ForeignKey("countries.id", ondelete="CASCADE"), index=True)
    date: Mapped[date] = mapped_column(Date, index=True)
    inflation_rate: Mapped[float | None] = mapped_column(Float)
    exchange_rate: Mapped[float | None] = mapped_column(Float)
    cpi: Mapped[float | None] = mapped_column(Float)


class Weather(Base):
    __tablename__ = "weather"
    __table_args__ = (UniqueConstraint("country_id", "admin1", "date", name="uq_weather_region_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    country_id: Mapped[int] = mapped_column(ForeignKey("countries.id", ondelete="CASCADE"), index=True)
    admin1: Mapped[str] = mapped_column(String(150))
    date: Mapped[date] = mapped_column(Date, index=True)
    avg_temp: Mapped[float | None] = mapped_column(Float)
    rainfall_mm: Mapped[float | None] = mapped_column(Float)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ForecastRun(Base):
    """One forecast request: which commodity / market, from which month, with which model.

    The same request (same series, start month, horizon and model) is stored once;
    asking again only updates `last_requested_at` and `request_count`.
    """

    __tablename__ = "forecast_runs"
    __table_args__ = (
        UniqueConstraint("commodity_id", "market_id", "base_date", "horizon", "model_name", "model_version",
                         name="uq_forecast_run"),
        Index("ix_forecast_run_series", "commodity_id", "market_id", "base_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    commodity_id: Mapped[int] = mapped_column(ForeignKey("commodities.id", ondelete="CASCADE"))
    market_id: Mapped[int] = mapped_column(ForeignKey("markets.id", ondelete="CASCADE"))
    base_date: Mapped[date] = mapped_column(Date)          # last month with a known price
    base_price: Mapped[float] = mapped_column(Float)
    horizon: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[str] = mapped_column(String(50))
    trend: Mapped[str | None] = mapped_column(String(10))  # up / stable / down for the next month
    expected_change_pct: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    request_count: Mapped[int] = mapped_column(Integer, default=1)

    commodity: Mapped[Commodity] = relationship()
    market: Mapped[Market] = relationship()
    points: Mapped[list["ForecastPoint"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="ForecastPoint.step")


class ForecastPoint(Base):
    """One predicted month of a forecast run."""

    __tablename__ = "forecast_points"
    __table_args__ = (UniqueConstraint("run_id", "step", name="uq_forecast_point"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("forecast_runs.id", ondelete="CASCADE"), index=True)
    step: Mapped[int] = mapped_column(Integer)              # 1 = the month after base_date
    target_date: Mapped[date] = mapped_column(Date, index=True)
    price: Mapped[float] = mapped_column(Float)
    lower: Mapped[float] = mapped_column(Float)
    upper: Mapped[float] = mapped_column(Float)

    run: Mapped[ForecastRun] = relationship(back_populates="points")
