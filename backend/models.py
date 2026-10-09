from pydantic import BaseModel, Field
from sqlalchemy import CheckConstraint, Column, Integer, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.mutable import MutableList
from sqlalchemy.orm import validates

from db import Base


class Variable(BaseModel):
    
    variable: str
    inj: int = Field(gt=0)
    area: str | None = None


class ExtractedVariables(Base):
    __tablename__ = "Extracted_variables"
    __table_args__ = (
        CheckConstraint(
            "jsonb_typeof(variables) = 'array'",
            name="ck_extracted_variables_array",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    variables = Column(
        MutableList.as_mutable(JSONB),
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )

    @validates("variables")
    def validate_variables(self, key, values):
        """Accept Variable instances or dictionaries and store JSON objects."""
        if not isinstance(values, list):
            raise ValueError("variables must be a list of Variable objects.")
        return [Variable.model_validate(value).model_dump() for value in values]


