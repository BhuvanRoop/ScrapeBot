import os
from typing import Annotated

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from contextlib import asynccontextmanager

if __package__:
    from .report_extractor import ExtractionError, extract_report
else:
    from report_extractor import ExtractionError, extract_report





class ExtractedVariable(BaseModel):
    variable: str
    inj: int
    area: str | None


class UploadedReport(BaseModel):
    variables: list[ExtractedVariable]

class ReportToSave(BaseModel):
    filename: str = Field(min_length=1)
    variables: list[ExtractedVariable] = Field(min_length=1)


MAX_UPLOAD_BYTES = 5 * 1024 * 1024

@asynccontextmanager
async def lifespan(app: FastAPI):
    from db import create_tables
    await create_tables()
    yield


app = FastAPI(lifespan=lifespan)


summary_reports=[
    {
        "bstandard_1": "31212",
        "bstandard_2": "31245",
        "bstandard_3": "31278",
        "bstandard_4": "31290",
        "bstandard_5": "31312",
        "bstandard_6": "31345",
        "bstandard_7": "31378",
        "bstandard_8": "31390",
    },
    {
        "bstandard_1": "31234",
        "bstandard_2": "31256",
        "bstandard_3": "31289",    
        "bstandard_4": "31301",
        "bstandard_5": "31323",
    },
    {
        "bstandard_1": "31256",
        "bstandard_2": "31278",     
        "bstandard_3": "31301",
        "bstandard_4": "31323",
        "bstandard_5": "31345",
        "bstandard_6": "31367",
    }
]

@app.get("/")
async def  home():
    return {"message": "Welcome to the FastAPI application!"}

@app.get("/report")
async def get_report(report_id: int | None = None):
    if(report_id is None or report_id<0 or report_id>=len(summary_reports)):
        return {"Summary Reports ":summary_reports}
    else:
        return {"Summary Report ":summary_reports[report_id]}

@app.post("/upload", response_model=UploadedReport)
async def extract_data(file: Annotated[UploadFile, File(description="Empower sample summary PDF")]):
    try:
        if not file.filename or not file.filename.casefold().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="Upload a file with a .pdf extension.")
        if file.content_type and file.content_type.casefold() not in {"application/pdf", "application/octet-stream"}:
            raise HTTPException(status_code=415, detail="The uploaded file must have a PDF content type.")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The PDF must be 5 MB or smaller.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded content is not a PDF.")
    try:
        # extract_report already returns {"variables": [...]}. PDF parsing is
        # synchronous work, so run it outside the async event loop.
        
        return await run_in_threadpool(extract_report, data)
    except ExtractionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

@app.post("/save")
async def saveData(reports: Annotated[list[ReportToSave], Body(min_length=1, max_length=5)]):
    try:
        print("reports  ",reports)
        for report in reports:
            print("hiiiiiiiii")
            print(report)
        
    

        return {
            "message": "Reports received.",
            "report_count": len(reports),
            "reports": [report.model_dump() for report in reports],
        }
    except ExtractionError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error




# Wrap the complete ASGI app so even unhandled 500 responses get CORS headers.
# Keep this after the route definitions; Uvicorn continues to use app:app.
app = CORSMiddleware(
    app=app,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:4173,http://127.0.0.1:4173",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
