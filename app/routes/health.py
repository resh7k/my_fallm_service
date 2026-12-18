from fastapi import APIRouter

router = APIRouter(
    tags=["Health"],
)


@router.get(
    "/healthz",
    summary="Проверка работоспособности сервиса",
)
async def health_check():
    return {"status": "ok"}
