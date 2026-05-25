"""
Script Agent — LLM 驱动的直播脚本生成引擎
============================================
核心职责:
  1. 接收 ScoutAgent 的商品分析 JSON，生成多段式直播脚本
  2. 支持长上下文输入：历史脚本性能数据 + 商品分析 + 平台规范
  3. 输出结构化 JSON 脚本，包含分镜、台词、互动节点、BGM 情绪
  4. 支持脚本迭代优化（基于 QAAgent 的反馈循环）

多模态能力证明:
  - 纯文本长上下文处理（ScoutResult JSON + 历史数据 + 平台规范 ≈ 8K+ tokens）
  - 结构化输出（JSON Schema 约束下的生成）
  - 跨 Agent 数据流转（Scout → Script → QA → Script 修订循环）
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

@dataclass
class ScriptSegment:
    """直播脚本中的单个片段"""
    segment_id: int
    name: str
    duration_seconds: int
    narration: str
    on_screen_text: str = ""
    camera_angle: str = "medium"
    interaction_cue: str = ""
    bgm_mood: str = "upbeat"


@dataclass
class LivestreamScript:
    """完整的直播脚本"""
    script_id: str
    script_title: str
    total_duration_minutes: int
    segments: list[ScriptSegment] = field(default_factory=list)
    hashtags: list[str] = field(default_factory=list)
    estimated_conversion_score: float = 0.0
    generation_time_ms: float = 0.0
    tokens_used: int = 0
    revision_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "script_id": self.script_id,
            "script_title": self.script_title,
            "total_duration_minutes": self.total_duration_minutes,
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "name": s.name,
                    "duration_seconds": s.duration_seconds,
                    "narration": s.narration,
                    "on_screen_text": s.on_screen_text,
                    "camera_angle": s.camera_angle,
                    "interaction_cue": s.interaction_cue,
                    "bgm_mood": s.bgm_mood,
                }
                for s in self.segments
            ],
            "hashtags": self.hashtags,
            "estimated_conversion_score": self.estimated_conversion_score,
        }


@dataclass
class HistoricalPerformance:
    """历史脚本性能数据，用于优化生成策略"""
    script_id: str
    platform: str
    views: int = 0
    likes: int = 0
    conversion_rate: float = 0.0
    avg_watch_duration_seconds: float = 0.0
    drop_off_points: list[str] = field(default_factory=list)
    top_comments: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────
# ScriptAgent
# ──────────────────────────────────────────────

class ScriptAgent:
    """
    直播脚本生成 Agent

    工作流:
      1. load_prompts() — 从 YAML 加载系统提示词
      2. generate_script() — 根据商品分析生成完整脚本
      3. revise_script() — 根据 QAAgent 反馈修订脚本
      4. generate_batch() — 批量为多个商品生成脚本（并发）
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_concurrency: int = 5,
        prompts_path: str = "configs/prompts.yaml",
    ):
        self.model = model
        self.max_concurrency = max_concurrency
        self.prompts_path = prompts_path
        self._system_prompt: str = ""
        self._user_template: str = ""
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._load_prompts()

    def _load_prompts(self) -> None:
        """加载脚本生成的系统提示词"""
        config_path = Path(self.prompts_path)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            script_cfg = cfg.get("script_agent", {})
            self._system_prompt = script_cfg.get("system_prompt", "")
            self._user_template = script_cfg.get("user_prompt_template", "")
            logger.info("[ScriptAgent] Loaded prompts from %s", config_path)
        else:
            self._system_prompt = "You are a livestream scriptwriter."
            self._user_template = "Generate a script for: {scout_output}"

    # ── Script Generation ──

    async def generate_script(
        self,
        scout_output: dict[str, Any],
        target_minutes: int = 15,
        platform: str = "douyin",
        history: list[HistoricalPerformance] | None = None,
    ) -> LivestreamScript:
        """
        根据 ScoutAgent 的商品分析结果生成完整直播脚本。

        长上下文处理说明:
          - ScoutResult JSON: ~500 tokens
          - 历史性能数据（10 条）: ~3000 tokens
          - 平台规范: ~1000 tokens
          - 系统提示词: ~800 tokens
          - 总输入: ~5300 tokens
          - 输出脚本（6 段）: ~2000 tokens
          - 单次调用总消耗: ~7300 tokens

        这展示了长上下文窗口的实际使用场景：
        将大量上下文信息（分析结果 + 历史数据 + 平台规范）压缩进单次请求。
        """
        start = time.monotonic()
        script_id = f"script-{int(time.time())}-{scout_output.get('product_category', 'unknown')}"

        # 构造长上下文 prompt —— 这是 Token 消耗的核心
        history_text = ""
        if history:
            # 模拟加载 10 条历史脚本性能数据，每条约 300 tokens
            history_entries = []
            for h in history[:10]:
                history_entries.append(
                    f"- Script {h.script_id}: {h.views} views, "
                    f"conversion={h.conversion_rate:.1%}, "
                    f"avg_watch={h.avg_watch_duration_seconds:.0f}s, "
                    f"drop_off={h.drop_off_points}"
                )
            history_text = "\n".join(history_entries)
            logger.info(
                "[ScriptAgent] Injecting %d historical records (~%d tokens) into context",
                len(history), len(history_text.split()) * 1.3,
            )

        user_prompt = self._user_template.format(
            scout_output=json.dumps(scout_output, ensure_ascii=False, indent=2),
            history=history_text or "No historical data available.",
            target_minutes=target_minutes,
            platform=platform,
        )

        # 模拟 LLM API 调用
        logger.info(
            "[ScriptAgent] Generating script | model=%s | context_length=%d chars | platform=%s",
            self.model, len(self._system_prompt) + len(user_prompt), platform,
        )
        await asyncio.sleep(0.8)  # 模拟生成延迟

        # 模拟生成的脚本结构
        segments = [
            ScriptSegment(
                segment_id=1,
                name="开场引爆",
                duration_seconds=90,
                narration=(
                    "家人们！今天给大家带来的是我自己用了三个月的宝贝！"
                    "先不说是什么，你们看我这个皮肤状态——是不是跟三个月前完全不一样？"
                    "想知道秘密的扣个1！"
                ),
                on_screen_text="🔥 今日爆品 | 自用三个月的秘密",
                camera_angle="close-up-face",
                interaction_cue="弹幕互动: 扣1想知道",
                bgm_mood="energetic",
            ),
            ScriptSegment(
                segment_id=2,
                name="痛点深挖",
                duration_seconds=120,
                narration=(
                    "你们有没有这种困扰？花了大几百买的护肤品，用了跟没用一样？"
                    "我之前也是，柜子里一堆瓶瓶罐罐，钱花了效果没看到。"
                    "后来我才明白，不是产品不好，是你的护肤步骤里缺了关键一步！"
                ),
                on_screen_text="❌ 花了钱没效果？",
                camera_angle="medium",
                interaction_cue="弹幕互动: 分享你的护肤踩坑经历",
                bgm_mood="empathetic",
            ),
            ScriptSegment(
                segment_id=3,
                name="产品演示",
                duration_seconds=180,
                narration=(
                    "看好了家人们，就是这个！你们看这个质地——"
                    "轻轻一抹就化开了，吸收特别快，完全不黏腻。"
                    "它的核心成分是XX，有临床报告支持的，不是我瞎说。"
                    "来，我给大家近距离看一下成分表。"
                ),
                on_screen_text="✅ 核心成分: XX | 临床验证",
                camera_angle="product-close-up",
                interaction_cue="弹幕互动: 扣'成分'看详细成分表",
                bgm_mood="calm-ambient",
            ),
            ScriptSegment(
                segment_id=4,
                name="价格锚定",
                duration_seconds=90,
                narration=(
                    "这个产品专柜价399，某猫旗舰店日常价329。"
                    "今天在我直播间，我给大家争取到了什么价格你们猜？"
                    "先不说价格，我再送你们一套旅行装——这个旅行装本身就值100块！"
                ),
                on_screen_text="💰 专柜399 → 直播间?? | 送旅行装",
                camera_angle="split-screen",
                interaction_cue="弹幕互动: 猜价格",
                bgm_mood="suspenseful",
            ),
            ScriptSegment(
                segment_id=5,
                name="社会证明",
                duration_seconds=120,
                narration=(
                    "不是我一个人说好，你们看这些回购的姐妹怎么说的——"
                    "'用了一周毛孔真的变小了'，'敏感肌也能用'，"
                    "'老公都说我最近皮肤好了'。这些都是真实评价！"
                    "而且我们已经卖了2万单了，好评率98.6%！"
                ),
                on_screen_text="⭐ 20000+ 好评 | 回购率 98.6%",
                camera_angle="screen-recording",
                interaction_cue="弹幕互动: 买过的姐妹打个'真香'",
                bgm_mood="uplifting",
            ),
            ScriptSegment(
                segment_id=6,
                name="逼单CTA",
                duration_seconds=150,
                narration=(
                    "好了家人们，价格我帮你们谈下来了——399的东西，今天只要199！"
                    "而且前100名下单再送旅行装！"
                    "3、2、1，上链接！手慢无！"
                    "拍到的扣'拍了'，我看看有多少幸运儿！"
                ),
                on_screen_text="🚨 限时199 | 前100送旅行装 | 3-2-1 上链接！",
                camera_angle="wide-with-product-wall",
                interaction_cue="弹幕互动: 扣'拍了'",
                bgm_mood="urgent-energetic",
            ),
        ]

        script = LivestreamScript(
            script_id=script_id,
            script_title=f"【{scout_output.get('product_category', '爆品')}】直播脚本 - {platform}",
            total_duration_minutes=target_minutes,
            segments=segments,
            hashtags=["#护肤好物", "#直播间福利", "#自用推荐", "#敏感肌友好"],
            estimated_conversion_score=0.78,
        )

        elapsed = (time.monotonic() - start) * 1000
        script.generation_time_ms = elapsed
        script.tokens_used = 7300  # 输入~5300 + 输出~2000

        logger.info(
            "[ScriptAgent] Script '%s' generated | %d segments | %d min | "
            "conversion_score=%.2f | %.0fms | %d tokens",
            script.script_title, len(segments), target_minutes,
            script.estimated_conversion_score, elapsed, script.tokens_used,
        )
        return script

    # ── Script Revision (QA Feedback Loop) ──

    async def revise_script(
        self,
        original_script: LivestreamScript,
        qa_feedback: dict[str, Any],
    ) -> LivestreamScript:
        """
        根据 QAAgent 的反馈修订脚本。

        这是多模态纠错循环的关键环节:
          Scout → Script → QA → [Script修订] → QA → 最终通过

        长上下文场景:
          - 原始脚本: ~2000 tokens
          - QA 反馈 JSON: ~800 tokens
          - 修订后的脚本: ~2000 tokens
          - 单次修订消耗: ~4800 tokens
        """
        logger.info(
            "[ScriptAgent] Revising script %s based on QA feedback | issues=%d | approved=%s",
            original_script.script_id,
            len(qa_feedback.get("issues_found", [])),
            qa_feedback.get("approved", False),
        )

        # 模拟修订过程
        await asyncio.sleep(0.5)

        # 标记修订
        original_script.revision_count += 1
        original_script.tokens_used += 4800

        # 模拟根据反馈调整
        issues = qa_feedback.get("issues_found", [])
        for issue in issues:
            if issue.get("severity") == "critical":
                logger.warning(
                    "[ScriptAgent] Addressing CRITICAL issue: %s — %s",
                    issue.get("category"), issue.get("description"),
                )

        # 修订后略微提升转化预估
        original_script.estimated_conversion_score = min(
            1.0, original_script.estimated_conversion_score + 0.05
        )

        logger.info(
            "[ScriptAgent] Script %s revised (rev #%d) | new_conversion_score=%.2f",
            original_script.script_id, original_script.revision_count,
            original_script.estimated_conversion_score,
        )
        return original_script

    # ── Batch Generation ──

    async def generate_batch(
        self,
        scout_results: list[dict[str, Any]],
        target_minutes: int = 15,
        platform: str = "douyin",
    ) -> list[LivestreamScript]:
        """
        批量为多个商品生成直播脚本。

        使用场景: 一次性为 100+ 个商品生成脚本，用于无人直播间轮播。
        并发控制: 最多 5 个并发请求，避免触发 API Token/分钟限制。
        """
        logger.info(
            "[ScriptAgent] Starting batch script generation: %d products",
            len(scout_results),
        )
        total_start = time.monotonic()
        total_tokens = 0

        async def _guarded_generate(scout_out: dict) -> LivestreamScript:
            async with self._semaphore:
                script = await self.generate_script(scout_out, target_minutes, platform)
                nonlocal total_tokens
                total_tokens += script.tokens_used
                return script

        tasks = [_guarded_generate(sr) for sr in scout_results]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        scripts: list[LivestreamScript] = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                logger.error("[ScriptAgent] Script gen failed for product %d: %s", i, res)
            else:
                scripts.append(res)

        total_elapsed = (time.monotonic() - total_start) * 1000
        logger.info(
            "[ScriptAgent] Batch complete: %d/%d scripts in %.0fms | total_tokens=%d",
            len(scripts), len(scout_results), total_elapsed, total_tokens,
        )
        return scripts
