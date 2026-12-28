from fastapi import FastAPI

app = FastAPI(title="HKO Weather Assistant")


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the server is running."""
    return {"status": "ok"}