from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    type: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
