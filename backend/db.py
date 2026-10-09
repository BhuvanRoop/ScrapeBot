from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker, declarative_base

database_url="postgresql://postgres:Password@localhost:5432/CC_Reports"

engine=create_engine(make_url(database_url).set(drivername="postgresql+psycopg"))
SessionLocal=sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base=declarative_base()

async def get_db():
    db=SessionLocal()
    try:
        yield db
    finally:
        db.close()

async def create_tables():
    Base.metadata.create_all(bind=engine)
    print("Tables created successfully.")