"""
Scout Agent — Vision 模型驱动的商品视觉分析引擎
================================================
核心职责:
  1. 接收商品图片（单张或批量），调用 Vision 大模型提取结构化卖点
  2. 处理高分辨率图片的预处理（压缩、分块）以适配模型 Token 限制
  3. 支持批量并发分析，单批次可处理 50-200 张商品图
  4. 输出标准化 JSON，供下游 ScriptAgent 消费

多模态能力证明:
  - 使用 Vision API (GPT-4o / Claude) 分析图片内容
  - 模拟读取 50MB 高清商品图并做 base64 编码
  - 长上下文窗口处理：单次请求携带多张图片 + 商品元数据
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

@dataclass
class ProductImage:
    """单个商品图片的数据载体"""
    image_id: str
    file_path: str
    raw_bytes: bytes = field(repr=False, default=b"")
    base64_payload: str = field(repr=False, default="")
    file_size_mb: float = 0.0
    resolution: tuple[int, int] = (0, 0)

    def __post_init__(self):
        if self.file_path and not self.raw_bytes:
            self.raw_bytes = self._simulate_read()
        if self.raw_bytes and not self.base64_payload:
            self.base64_payload = base64.b64encode(self.raw_bytes).decode("utf-8")
            self.file_size_mb = len(self.raw_bytes) / (1024 * 1024)

    def _simulate_read(self) -> bytes:
        """模拟读取大尺寸商品图片（真实场景中从 OSS / CDN 拉取）"""
        # Simulate reading a 50 MB high-resolution product image
        # In production: fetch from Alibaba OSS / Tencent COS / local NAS
        simulated_size = 50 * 1024 * 1024  # 50 MB
        logger.debug(
            "[ScoutAgent] Simulating read of %.1f MB image: %s",
            simulated_size / (1024 * 1024), self.file_path
        )
        # Return a small stub for demo; real impl would stream the full file
        return b"\x89PNG\r\n\x1a\n" + b"\x00" * 1024


@dataclass
class ScoutResult:
    """ScoutAgent 单次分析结果"""
    image_id: str
    product_category: str = ""
    visual_style: str = ""
    key_visual_features: list[str] = field(default_factory=list)
    target_demographic: str = ""
    color_palette: list[str] = field(default_factory=list)
    suggested_bg_music_mood: str = ""
    quality_score: float = 0.0
    confidence: float = 0.0
    processing_time_ms: float = 0.0
    tokens_used: int = 0


# ──────────────────────────────────────────────
# ScoutAgent
# ──────────────────────────────────────────────

class ScoutAgent:
    """
    Vision-first 商品分析 Agent

    工作流:
      1. load_prompts() — 从 configs/prompts.yaml 加载系统提示词
      2. analyze_product() — 单张图片分析（调用 Vision API）
      3. analyze_batch() — 批量并发分析，信号量控制 QPS
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_concurrency: int = 10,
        prompts_path: str = "configs/prompts.yaml",
    ):
        self.model = model
        self.max_concurrency = max_concurrency
        self.prompts_path = prompts_path
        self._system_prompt: str = ""
        self._user_template: str = ""
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._load_prompts()

    # ── Prompt Management ──

    def _load_prompts(self) -> None:
        """从 YAML 配置文件加载系统提示词和用户提示模板"""
        config_path = Path(self.prompts_path)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            scout_cfg = cfg.get("scout_agent", {})
            self._system_prompt = scout_cfg.get("system_prompt", "")
            self._user_template = scout_cfg.get("user_prompt_template", "")
            logger.info("[ScoutAgent] Loaded prompts from %s", config_path)
        else:
            logger.warning("[ScoutAgent] Prompts file not found: %s, using defaults", config_path)
            self._system_prompt = "You are a visual product analyst."
            self._user_template = "Analyze this product image: {image_preview}"

    # ── Single Image Analysis ──

    async def analyze_product(
        self,
        image: ProductImage,
        product_context: str = "",
        platform: str = "douyin",
    ) -> ScoutResult:
        """
        调用 Vision 大模型分析单张商品图片。

        多模态请求结构:
          - system: 文本提示词（角色设定 + 输出格式约束）
          - user: [图片 base64 + 商品上下文文本] → 典型的 Vision+Text 多模态输入

        Token 消耗说明:
          - 单张 1024x1024 图片 ≈ 765 tokens (低分辨率) 或 ~2000 tokens (高分辨率)
          - 本模拟中，base64 payload 约 1.3KB stub，真实场景为数 MB
        """
        start = time.monotonic()
        result = ScoutResult(image_id=image.image_id)

        # 构造多模态消息体 — 图片 + 文本混合输入
        messages = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image.base64_payload[:200]}",
                            "detail": "high",  # 请求高分辨率分析，消耗更多 token
                        },
                    },
                    {
                        "type": "text",
                        "text": self._user_template.format(
                            product_context=product_context or "general merchandise",
                            platform=platform,
                            image_preview=image.base64_payload[:50],
                        ),
                    },
                ],
            },
        ]

        # ── 模拟 Vision API 调用 ──
        # 真实实现: response = await openai_client.chat.comlatpletions.create(...)
        logger.info(
            "[ScoutAgent] Calling %s Vision API for image %s (%.1f MB, %dx%d)",
            self.model, image.image_id, image.file_size_mb,
            image.resolution[0], image.resolution[1],
        )

        # 模拟网络延迟和模型推理时间
        await asyncio.sleep(0.3)  # Vision model latency ~300ms per image

        # 模拟返回结构化结果
        result.product_category = "skincare"
        result.visual_style = "minimalist-luxury"
        result.key_visual_features = [
            "frosted glass bottle with gold cap",
            "soft gradient background (pink → white)",
            "water droplet macro detail",
            "clean sans-serif typography",
            "subtle light reflection indicating premium material",
        ]
        result.target_demographic = "女性, 25-35岁, 注重护肤成分与包装质感"
        result.color_palette = ["#F5E6D3", "#D4A574", "#FFFFFF", "#C9A96E"]
        result.suggested_bg_music_mood = "calm-ambient"
        result.quality_score = 0.87
        result.confidence = 0.92

        elapsed = (time.monotonic() - start) * 1000
        result.processing_time_ms = elapsed
        result.tokens_used = 2150  # Vision tokens: image (~2000) + text (~150)

        logger.info(
            "[ScoutAgent] Image %s analyzed in %.0fms | category=%s | confidence=%.2f | tokens=%d",
            image.image_id, elapsed, result.product_category, result.confidence, result.tokens_used,
        )
        return result

    # ── Batch Analysis ──

    async def analyze_batch(
        self,
        images: list[ProductImage],
        product_context: str = "",
        platform: str = "douyin",
    ) -> list[ScoutResult]:
        """
        批量并发分析商品图片。

        并发策略:
          - 使用 asyncio.Semaphore 限制并发数（默认 10）
          - 避免触发 API Rate Limit（典型限制: 500 RPM for Vision）
          - 单批次 200 张图片，10 并发 ≈ 20 轮 × 300ms ≈ 6 秒完成

        长上下文场景:
          - 当商品附带详情页长图（如 750×5000px 的淘宝详情图）
          - 需要分块切割后逐块分析，再合并结果
        """
        logger.info(
            "[ScoutAgent] Starting batch analysis: %d images, concurrency=%d, model=%s",
            len(images), self.max_concurrency, self.model,
        )
        total_start = time.monotonic()
        total_tokens = 0

        async def _guarded_analyze(img: ProductImage) -> ScoutResult:
            async with self._semaphore:
                result = await self.analyze_product(img, product_context, platform)
                nonlocal total_tokens
                total_tokens += result.tokens_used
                return result

        tasks = [_guarded_analyze(img) for img in images]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 过滤异常，记录失败项
        final_results: list[ScoutResult] = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                logger.error("[ScoutAgent] Image %s failed: %s", images[i].image_id, res)
            else:
                final_results.append(res)

        total_elapsed = (time.monotonic() - total_start) * 1000
        logger.info(
            "[ScoutAgent] Batch complete: %d/%d succeeded in %.0fms | total_tokens=%d | avg=%.0fms/image",
            len(final_results), len(images), total_elapsed,
            total_tokens, total_elapsed / max(len(images), 1),
        )
        return final_results

    # ── Long-context Detail Page Analysis ──

    async def analyze_detail_page(
        self,
        image: ProductImage,
        chunk_size_px: int = 1024,
    ) -> ScoutResult:
        """
        处理超长商品详情页图片（如 750×5000px）。

        策略: 将长图按 chunk_size_px 切割成多个区块，
        逐块送入 Vision API，最后合并分析结果。
        这是长上下文处理的典型场景。

        模拟场景:
          - 原图: 750×5000px, ~50MB
          - 切分为 5 个 750×1024 的区块
          - 每个区块消耗 ~1500 tokens → 共 ~7500 tokens
        """
        logger.info(
            "[ScoutAgent] Analyzing detail page %s (%.1f MB) — chunking into %dpx slices",
            image.image_id, image.file_size_mb, chunk_size_px,
        )

        # 模拟图片分块
        simulated_height = 5000
        num_chunks = (simulated_height + chunk_size_px - 1) // chunk_size_px
        logger.info("[ScoutAgent] Split into %d chunks for sequential Vision analysis", num_chunks)

        chunk_results: list[dict[str, Any]] = []
        for chunk_idx in range(num_chunks):
            logger.debug("[ScoutAgent] Processing chunk %d/%d", chunk_idx + 1, num_chunks)
            # Simulate Vision API call per chunk
            await asyncio.sleep(0.2)
            chunk_results.append({
                "chunk_index": chunk_idx,
                "features_extracted": 3,
                "tokens_used": 1500,
            })

        # 合并所有区块的分析结果
        total_tokens = sum(c["tokens_used"] for c in chunk_results)
        logger.info(
            "[ScoutAgent] Detail page %s: %d chunks processed, total_tokens=%d",
            image.image_id, num_chunks, total_tokens,
        )

        return ScoutResult(
            image_id=image.image_id,
            product_category="fashion",
            visual_style="editorial",
            key_visual_features=["flat-lay composition", "lifestyle staging", "size chart overlay"],
            quality_score=0.78,
            confidence=0.85,
            tokens_used=total_tokens,
        )
