import sqlalchemy
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.orm import sessionmaker, declarative_base
from datetime import datetime

DATABASE_URL = "sqlite:///./mlops_telemetry.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread":False})
Base = declarative_base()

SessionLocal = sessionmaker(autocommit = False, autoflush = False, bind = engine)


class TriageLog(Base):
    __tablename__ = "triage_logs"

    id = Column(Integer,primary_key = True)
    timestamp = Column(DateTime, default = datetime.now())
    pain_level = Column(Float)
    heart_rate = Column(Float)
    age = Column(Float)
    temperature  = Column(Float)
    ai_prediction = Column(Float)
    is_corrected = Column(Boolean,default = False)
    human_correction = Column(Integer, nullable=True)

Base.metadata.create_all(bind = engine)
