from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator

from app.services.lyrics_generator import LyricsGenerator, ModelNotReadyError

router = APIRouter(prefix="/api/v1", tags=["歌词生成"])


class GenerateLyricsRequest(BaseModel):
    start_text: str = Field(..., min_length=1, max_length=40, description="歌词起始文字")
    length: int = Field(40, ge=5, le=200, description="继续生成的词数")
    temperature: float = Field(0.85, ge=0.2, le=1.8, description="随机度")
    top_k: int = Field(12, ge=1, le=50, description="每一步候选词数量")
    seed: int | None = Field(None, ge=0, le=2_147_483_647, description="可复现随机种子")

    @field_validator("start_text")
    @classmethod
    def start_text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("起始词不能为空")
        return value


class GenerateLyricsResponse(BaseModel):
    lyrics: str
    start_text: str
    generated_length: int
    model: str = "word-rnn"


def get_generator(request: Request) -> LyricsGenerator:
    return request.app.state.lyrics_generator


@router.get("/health", summary="服务健康检查")
def health(generator: Annotated[LyricsGenerator, Depends(get_generator)]) -> dict[str, object]:
    return {"status": "ok", "model_ready": generator.is_ready}


@router.get("/model/status", summary="查看模型状态")
def model_status(
    generator: Annotated[LyricsGenerator, Depends(get_generator)],
) -> dict[str, object]:
    return generator.status()


@router.post(
    "/lyrics/generate",
    response_model=GenerateLyricsResponse,
    summary="根据起始词生成歌词",
)
def generate_lyrics(
    payload: GenerateLyricsRequest,
    generator: Annotated[LyricsGenerator, Depends(get_generator)],
) -> GenerateLyricsResponse:
    try:
        lyrics = generator.generate(
            start_text=payload.start_text,
            length=payload.length,
            temperature=payload.temperature,
            top_k=payload.top_k,
            seed=payload.seed,
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return GenerateLyricsResponse(
        lyrics=lyrics,
        start_text=payload.start_text,
        generated_length=payload.length,
    )

