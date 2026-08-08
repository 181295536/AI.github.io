from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.services.lyrics_generator import LyricsGenerator, ModelNotReadyError

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = Path(os.getenv("LYRICS_MODEL_PATH", BASE_DIR / "model" / "lyrics_rnn.pt"))
LEGACY_MODEL_PATH = Path("D:/PythonProject/python_to_object/nlp/model/model.pth")
LEGACY_CORPUS_PATH = Path("D:/PythonProject/python_to_object/nlp/jaychou_lyrics.txt")

if "LYRICS_MODEL_PATH" not in os.environ and not MODEL_PATH.exists() and LEGACY_MODEL_PATH.exists():
    MODEL_PATH = LEGACY_MODEL_PATH

CORPUS_PATH_VALUE = os.getenv("LYRICS_CORPUS_PATH")
if CORPUS_PATH_VALUE:
    CORPUS_PATH: Path | None = Path(CORPUS_PATH_VALUE)
elif MODEL_PATH == LEGACY_MODEL_PATH and LEGACY_CORPUS_PATH.exists():
    CORPUS_PATH = LEGACY_CORPUS_PATH
else:
    CORPUS_PATH = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    generator = LyricsGenerator(MODEL_PATH, CORPUS_PATH)
    try:
        generator.load()
    except ModelNotReadyError:
        # 服务仍可启动，API 会明确提示先训练模型。
        pass
    app.state.lyrics_generator = generator
    yield


app = FastAPI(
    title="AI 歌词生成器 API",
    description="输入起始文字，由词粒度 RNN 继续创作歌词。",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
