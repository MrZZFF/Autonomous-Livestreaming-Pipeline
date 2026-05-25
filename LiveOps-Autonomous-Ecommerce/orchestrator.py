#!/usr/bin/env python3
"""
Orchestrator — 多模态电商直播流水线主调度器
============================================
完整展示一条端到端的多模态处理链路:
  1. ScoutAgent (Vision)  → 分析商品图片，提取结构化卖点
  2. ScriptAgent (Text)   → 根据卖点生成多段式直播脚本
  3. QAAgent (Multimodal) → 审核脚本+模拟视频帧+音频描述
  4. 修订循环             → QA 不通过则 ScriptAgent 迭代修订
  5. 批量模式             → 演示处理数百个商品的并发流水线

运行方式:
  python orchestrator.py                  # 单商品演示
  python orchestrator.py --batch 50       # 50 个商品批量处理
  python orchestrator.py --batch 200      # 200 个商品（展示高并发 + 高 Token 消耗）

Token 消耗估算 (单商品):
  ScoutAgent:  ~2,150 tokens  (Vision API: 图片 + 文本)
  ScriptAgent: ~7,300 tokens  (长上下文输入 + 结构化输出)
  QAAgent:     ~6,500 tokens  (多模态审核: 文本 + 图片帧 + 音频)
  修订循环:    ~4,800 tokens  (平均 1 次修订)
  总计:        ~20,750 tokens / 商品

Token 消耗估算 (200 商品批量):
  总计:        ~4,150,000 tokens  (展示高频调用需求)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

# Rich terminal output
try:
    from rich.console import Console
    from rich.logging import RichHandler
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from agents import ScoutAgent, ScriptAgent, QAAgent
from agents.scout_agent import ProductImage
from agents.qa_agent import VideoFrame, AudioDescription

# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    """配置日志系统"""
    level = logging.DEBUG if verbose else logging.INFO

    if HAS_RICH:
        logging.basicConfig(
            level=level,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
        )
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )


logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Pipeline Orchestrator
# ──────────────────────────────────────────────

class LiveOpsOrchestrator:
    """
    多模态电商直播流水线主调度器

    核心流程:
      1. 接收商品图片列表
      2. ScoutAgent 并发分析所有图片 → 提取卖点
      3. ScriptAgent 为每个商品生成直播脚本
      4. QAAgent 审核每个脚本 + 模拟视频素材
      5. 不通过的脚本进入修订循环（最多 3 轮）
      6. 汇总最终结果，计算总 Token 消耗
    """

    def __init__(
        self,
        scout_model: str = "gpt-4o",
        script_model: str = "gpt-4o",
        qa_model: str = "gpt-4o",
        max_revisions: int = 3,
        target_script_minutes: int = 15,
        platform: str = "douyin",
    ):
        self.scout = ScoutAgent(model=scout_model)
        self.scripter = ScriptAgent(model=script_model)
        self.qa = QAAgent(model=qa_model)
        self.max_revisions = max_revisions
        self.target_minutes = target_script_minutes
        self.platform = platform

        # 全局统计
        self._total_tokens = 0
        self._total_api_calls = 0

    # ── Single Product Pipeline ──

    async def process_single_product(
        self,
        product_images: list[ProductImage],
        product_id: str,
    ) -> dict:
        """
        处理单个商品的完整流水线。

        流程图:
          ┌─────────────┐
          │ ProductImage │  (1-N 张商品图片)
          └──────┬──────┘
                 ▼
          ┌──────────────┐
          │  ScoutAgent   │  Vision API → 结构化卖点 JSON
          │  (Vision)     │  Token: ~2,150
          └──────┬───────┘
                 ▼
          ┌──────────────┐
          │ ScriptAgent   │  长上下文 LLM → 多段式直播脚本
          │ (Text/Long)   │  Token: ~7,300
          └──────┬───────┘
                 ▼
          ┌──────────────┐
          │   QAAgent     │  多模态审核 (文本+图片帧+音频)
          │ (Multimodal)  │  Token: ~6,500
          └──────┬───────┘
                 ▼
            ┌─────────┐
            │ Approved?│
            └────┬────┘
            Yes  │  No → ScriptAgent 修订 (Token: ~4,800/轮)
                 ▼                 │
          ┌─────────────┐         └──→ 回到 QAAgent
          │   Output     │
          └─────────────┘
        """
        pipeline_start = time.monotonic()
        logger.info("=" * 60)
        logger.info("[Pipeline] Starting product: %s (%d images)", product_id, len(product_images))
        logger.info("=" * 60)

        # ── Stage 1: Vision Analysis ──
        logger.info("[Stage 1/4] ScoutAgent: Analyzing product images via Vision API...")
        scout_results = await self.scout.analyze_batch(
            images=product_images,
            product_context=f"product_id={product_id}",
            platform=self.platform,
        )

        if not scout_results:
            logger.error("[Pipeline] ScoutAgent returned no results for %s", product_id)
            return {"product_id": product_id, "status": "failed", "stage": "scout"}

        scout_tokens = sum(r.tokens_used for r in scout_results)
        self._total_tokens += scout_tokens
        self._total_api_calls += len(scout_results)

        # 取第一个结果作为代表（真实场景中会合并多张图的分析）
        primary_scout = scout_results[0]
        scout_output = {
            "product_category": primary_scout.product_category,
            "visual_style": primary_scout.visual_style,
            "key_visual_features": primary_scout.key_visual_features,
            "target_demographic": primary_scout.target_demographic,
            "color_palette": primary_scout.color_palette,
            "suggested_bg_music_mood": primary_scout.suggested_bg_music_mood,
            "quality_score": primary_scout.quality_score,
            "confidence": primary_scout.confidence,
        }

        # ── Stage 2: Script Generation ──
        logger.info("[Stage 2/4] ScriptAgent: Generating livestream script (long-context)...")
        script = await self.scripter.generate_script(
            scout_output=scout_output,
            target_minutes=self.target_minutes,
            platform=self.platform,
        )
        self._total_tokens += script.tokens_used
        self._total_api_calls += 1

        # ── Stage 3: QA Review Loop ──
        logger.info("[Stage 3/4] QAAgent: Multi-modal content review...")

        # 模拟视频帧截图（从生成的脚本中提取关键时间点）
        simulated_frames = [
            VideoFrame(
                frame_id=f"frame-{product_id}-{i}",
                timestamp_seconds=i * 30,
                base64_data="iVBORw0KGgoAAAANSUhEUg==" * 5,  # 模拟 base64
                resolution=(1920, 1080),
            )
            for i in range(6)  # 6 个关键帧
        ]

        # 模拟音频描述
        audio_desc = AudioDescription(
            duration_seconds=script.total_duration_minutes * 60,
            avg_volume_db=-12.0,
            peak_volume_db=-3.0,
            silence_ratio=0.05,
            speech_clarity_score=0.92,
        )

        # QA 审核循环
        qa_result = None
        for revision_round in range(self.max_revisions + 1):
            if revision_round > 0:
                logger.info(
                    "[Stage 3/4] Revision round %d/%d — ScriptAgent revising based on QA feedback...",
                    revision_round, self.max_revisions,
                )
                script = await self.scripter.revise_script(
                    original_script=script,
                    qa_feedback={
                        "issues_found": [
                            {
                                "severity": i.severity,
                                "category": i.category,
                                "description": i.description,
                                "suggested_fix": i.suggested_fix,
                            }
                            for i in qa_result.issues_found
                        ],
                        "approved": qa_result.approved,
                    },
                )
                self._total_tokens += script.tokens_used
                self._total_api_calls += 1

            qa_result = await self.qa.review_asset_bundle(
                script_text=json.dumps(script.to_dict(), ensure_ascii=False, indent=2),
                script_id=script.script_id,
                video_frames=simulated_frames,
                audio_desc=audio_desc,
                platform_guidelines=self.platform,
            )
            self._total_tokens += qa_result.tokens_used
            self._total_api_calls += 1

            if qa_result.approved:
                logger.info("[Stage 3/4] QA PASSED on round %d", revision_round)
                break

            if revision_round == self.max_revisions:
                logger.warning(
                    "[Stage 3/4] QA FAILED after %d revision rounds — proceeding with best effort",
                    self.max_revisions + 1,
                )

        # ── Stage 4: Output ──
        pipeline_elapsed = (time.monotonic() - pipeline_start) * 1000

        result = {
            "product_id": product_id,
            "status": "completed",
            "scout_output": scout_output,
            "script": script.to_dict(),
            "qa_review": {
                "review_id": qa_result.review_id,
                "overall_score": qa_result.overall_score,
                "dimensions": qa_result.dimensions,
                "approved": qa_result.approved,
                "issues_count": len(qa_result.issues_found),
            },
            "stats": {
                "total_tokens": scout_tokens + script.tokens_used + qa_result.tokens_used,
                "total_api_calls": len(scout_results) + 1 + 1,
                "revision_count": script.revision_count,
                "pipeline_time_ms": pipeline_elapsed,
            },
        }

        logger.info("[Pipeline] Product %s completed in %.0fms", product_id, pipeline_elapsed)
        return result

    # ── Batch Pipeline ──

    async def process_batch(
        self,
        product_count: int,
        images_per_product: int = 3,
    ) -> dict:
        """
        批量处理多个商品的完整流水线。

        模拟场景:
          - product_count 个商品
          - 每个商品 images_per_product 张图片
          - 展示高并发 + 高 Token 消耗的实际场景

        Token 消耗估算:
          - 单商品: ~20,750 tokens
          - 100 商品: ~2,075,000 tokens
          - 200 商品: ~4,150,000 tokens
        """
        logger.info("=" * 60)
        logger.info("[Batch] Starting batch processing: %d products", product_count)
        logger.info("=" * 60)

        batch_start = time.monotonic()

        # 生成模拟商品图片
        all_products: list[tuple[str, list[ProductImage]]] = []
        for p_idx in range(product_count):
            product_id = f"product-{p_idx:04d}"
            images = [
                ProductImage(
                    image_id=f"{product_id}-img-{i}",
                    file_path=f"s3://liveops-assets/{product_id}/image_{i}.jpg",
                    resolution=(1024, 1024),
                )
                for i in range(images_per_product)
            ]
            all_products.append((product_id, images))

        # 并发处理所有商品（使用信号量控制并发度）
        max_pipeline_concurrency = 5
        semaphore = asyncio.Semaphore(max_pipeline_concurrency)

        async def _process_with_limit(pid: str, imgs: list[ProductImage]) -> dict:
            async with semaphore:
                return await self.process_single_product(imgs, pid)

        tasks = [_process_with_limit(pid, imgs) for pid, imgs in all_products]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 汇总统计
        succeeded = [r for r in results if isinstance(r, dict) and r.get("status") == "completed"]
        failed = [r for r in results if isinstance(r, Exception)]

        batch_elapsed = (time.monotonic() - batch_start) * 1000

        summary = {
            "batch_summary": {
                "total_products": product_count,
                "succeeded": len(succeeded),
                "failed": len(failed),
                "total_time_ms": batch_elapsed,
                "avg_time_per_product_ms": batch_elapsed / max(product_count, 1),
            },
            "token_summary": {
                "total_tokens_consumed": self._total_tokens,
                "total_api_calls": self._total_api_calls,
                "avg_tokens_per_product": self._total_tokens / max(len(succeeded), 1),
                "estimated_cost_usd": self._total_tokens * 0.000005,  # ~$5/M tokens
            },
            "products": succeeded,
        }

        return summary


# ──────────────────────────────────────────────
# Demo Runner
# ──────────────────────────────────────────────

async def run_demo(batch_size: int = 1, verbose: bool = False) -> None:
    """运行演示"""
    setup_logging(verbose)

    if HAS_RICH:
        console = Console()
        console.print(Panel.fit(
            "[bold cyan]LiveOps Autonomous Ecommerce Pipeline[/bold cyan]\n"
            "[dim]Multi-modal AI-powered livestream content generation[/dim]",
            border_style="cyan",
        ))
    else:
        logger.info("LiveOps Autonomous Ecommerce Pipeline")
        logger.info("Multi-modal AI-powered livestream content generation")

    orchestrator = LiveOpsOrchestrator(
        scout_model="gpt-4o",
        script_model="gpt-4o",
        qa_model="gpt-4o",
        max_revisions=3,
        target_script_minutes=15,
        platform="douyin",
    )

    if batch_size == 1:
        # ── 单商品演示 ──
        demo_images = [
            ProductImage(
                image_id="demo-skincare-001",
                file_path="s3://liveops-assets/skincare-serum/hero_shot.jpg",
                resolution=(1024, 1024),
            ),
            ProductImage(
                image_id="demo-skincare-002",
                file_path="s3://liveops-assets/skincare-serum/detail_page.jpg",
                resolution=(750, 5000),  # 超长详情页
            ),
            ProductImage(
                image_id="demo-skincare-003",
                file_path="s3://liveops-assets/skincare-serum/texture_closeup.jpg",
                resolution=(1024, 1024),
            ),
        ]

        result = await orchestrator.process_single_product(
            product_images=demo_images,
            product_id="skincare-serum-v2",
        )

        # 打印结果
        if HAS_RICH:
            table = Table(title="Pipeline Result", box=box.ROUNDED)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            table.add_row("Product ID", result["product_id"])
            table.add_row("Status", result["status"])
            table.add_row("Category", result["scout_output"]["product_category"])
            table.add_row("Script Segments", str(len(result["script"]["segments"])))
            table.add_row("QA Score", f"{result['qa_review']['overall_score']:.3f}")
            table.add_row("QA Approved", str(result["qa_review"]["approved"]))
            table.add_row("Issues Found", str(result["qa_review"]["issues_count"]))
            table.add_row("Revisions", str(result["stats"]["revision_count"]))
            table.add_row("Total Tokens", f"{result['stats']['total_tokens']:,}")
            table.add_row("API Calls", str(result["stats"]["total_api_calls"]))
            table.add_row("Pipeline Time", f"{result['stats']['pipeline_time_ms']:.0f}ms")
            console.print(table)

            # 打印脚本片段
            console.print("\n[bold]Generated Script Segments:[/bold]")
            for seg in result["script"]["segments"]:
                console.print(
                    f"  [cyan]Segment {seg['segment_id']}[/cyan] — "
                    f"[yellow]{seg['name']}[/yellow] ({seg['duration_seconds']}s)"
                )
                console.print(f"    [dim]{seg['narration'][:60]}...[/dim]")
        else:
            logger.info("Result: %s", json.dumps(result, ensure_ascii=False, indent=2))

    else:
        # ── 批量演示 ──
        summary = await orchestrator.process_batch(
            product_count=batch_size,
            images_per_product=3,
        )

        if HAS_RICH:
            table = Table(title="Batch Processing Summary", box=box.ROUNDED)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            bs = summary["batch_summary"]
            ts = summary["token_summary"]
            table.add_row("Total Products", str(bs["total_products"]))
            table.add_row("Succeeded", str(bs["succeeded"]))
            table.add_row("Failed", str(bs["failed"]))
            table.add_row("Total Time", f"{bs['total_time_ms'] / 1000:.1f}s")
            table.add_row("Avg Time/Product", f"{bs['avg_time_per_product_ms']:.0f}ms")
            table.add_row("Total Tokens", f"{ts['total_tokens_consumed']:,}")
            table.add_row("Total API Calls", str(ts["total_api_calls"]))
            table.add_row("Avg Tokens/Product", f"{ts['avg_tokens_per_product']:,}")
            table.add_row("Est. Cost (USD)", f"${ts['estimated_cost_usd']:.2f}")
            console.print(table)
        else:
            logger.info("Batch summary: %s", json.dumps(summary["batch_summary"], indent=2))
            logger.info("Token summary: %s", json.dumps(summary["token_summary"], indent=2))


# ──────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LiveOps Autonomous Ecommerce — Multi-modal pipeline orchestrator",
    )
    parser.add_argument(
        "--batch", type=int, default=1,
        help="Number of products to process (default: 1 for single demo)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    asyncio.run(run_demo(batch_size=args.batch, verbose=args.verbose))


if __name__ == "__main__":
    main()
