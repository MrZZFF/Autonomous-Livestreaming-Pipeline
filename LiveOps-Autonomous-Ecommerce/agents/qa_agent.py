"""
QA Agent — 多模态内容质量审核引擎
===================================
核心职责:
  1. 接收生成的直播脚本 + 模拟视频帧截图 + 音频描述
  2. 对多模态素材进行综合质量评分和合规审查
  3. 输出结构化的 Review 报告，标记需要修订的问题
  4. 驱动 ScriptAgent 的修订循环，直到质量达标

多模态能力证明:
  - 同时处理文本（脚本）、图片（视频帧截图）、音频描述（波形特征）
  - 跨模态一致性校验（台词与画面是否匹配、BGM 情绪是否匹配）
  - 合规审查（广告法违禁词、医疗声明、虚假宣传检测）
"""

from __future__ import annotations

import asyncio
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
class QAIssue:
    """QA 审核发现的问题"""
    severity: str  # "critical" | "major" | "minor"
    category: str  # "pacing" | "visual" | "compliance" | "consistency"
    description: str
    suggested_fix: str
    timestamp_range: str = ""


@dataclass
class QAResult:
    """QA 审核完整结果"""
    review_id: str
    script_id: str
    overall_score: float = 0.0
    dimensions: dict[str, float] = field(default_factory=dict)
    issues_found: list[QAIssue] = field(default_factory=list)
    approved: bool = False
    revision_notes: str = ""
    review_time_ms: float = 0.0
    tokens_used: int = 0


@dataclass
class VideoFrame:
    """视频帧截图（用于视觉审核）"""
    frame_id: str
    timestamp_seconds: float
    base64_data: str = ""
    resolution: tuple[int, int] = (1920, 1080)


@dataclass
class AudioDescription:
    """音频波形描述（用于音频质量审核）"""
    duration_seconds: float
    sample_rate: int = 44100
    avg_volume_db: float = -12.0
    peak_volume_db: float = -3.0
    silence_ratio: float = 0.05
    background_noise_level: str = "low"
    speech_clarity_score: float = 0.9


# ──────────────────────────────────────────────
# QA Agent
# ──────────────────────────────────────────────

class QAAgent:
    """
    多模态质量审核 Agent

    工作流:
      1. load_prompts() — 加载审核标准提示词
      2. review_asset_bundle() — 审核完整的素材包（脚本+帧+音频）
      3. review_batch() — 批量审核多个素材包

    审核维度:
      - script_coherence: 脚本逻辑连贯性
      - visual_appeal: 视觉吸引力
      - audio_quality: 音频质量
      - brand_safety: 品牌安全 / 合规
      - conversion_potential: 转化潜力
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_concurrency: int = 5,
        prompts_path: str = "configs/prompts.yaml",
        approval_threshold: float = 0.75,
    ):
        self.model = model
        self.max_concurrency = max_concurrency
        self.prompts_path = prompts_path
        self.approval_threshold = approval_threshold
        self._system_prompt: str = ""
        self._user_template: str = ""
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._load_prompts()

    def _load_prompts(self) -> None:
        """加载 QA 审核的系统提示词"""
        config_path = Path(self.prompts_path)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            qa_cfg = cfg.get("qa_agent", {})
            self._system_prompt = qa_cfg.get("system_prompt", "")
            self._user_template = qa_cfg.get("user_prompt_template", "")
            logger.info("[QAAgent] Loaded prompts from %s", config_path)
        else:
            self._system_prompt = "You are a content QA reviewer."
            self._user_template = "Review: {script_text}"

    # ── Compliance Check ──

    def _check_compliance(self, script_text: str) -> list[QAIssue]:
        """
        合规审查 — 检测广告法违禁词和虚假宣传。

        这是一个纯文本预处理步骤，在调用大模型之前先做规则过滤，
        减少无效的 API 调用。
        """
        issues: list[QAIssue] = []

        # 广告法违禁词库（简化示例）
        forbidden_patterns = {
            "最好": ("critical", "使用绝对化用语违反广告法"),
            "第一": ("critical", "使用绝对化用语违反广告法"),
            "100%有效": ("major", "功效承诺需有临床数据支持"),
            "根治": ("critical", "医疗声明违规"),
            "国家级": ("critical", "使用国家级用语违规"),
            "无副作用": ("major", "安全性声明需有临床数据支持"),
        }

        for keyword, (severity, desc) in forbidden_patterns.items():
            if keyword in script_text:
                issues.append(QAIssue(
                    severity=severity,
                    category="compliance",
                    description=f"检测到违禁词 '{keyword}': {desc}",
                    suggested_fix=f"移除或替换 '{keyword}'，使用合规表述",
                ))

        if issues:
            logger.warning("[QAAgent] Compliance pre-check found %d issues", len(issues))

        return issues

    # ── Single Asset Bundle Review ──

    async def review_asset_bundle(
        self,
        script_text: str,
        script_id: str,
        video_frames: list[VideoFrame] | None = None,
        audio_desc: AudioDescription | None = None,
        platform_guidelines: str = "douyin",
    ) -> QAResult:
        """
        审核一个完整的直播素材包。

        多模态输入:
          1. 文本: 直播脚本全文 (~2000 tokens)
          2. 图片: 视频帧截图的 base64 编码 (每帧 ~500 tokens, 通常 5-10 帧)
          3. 音频: 波形描述特征 (~200 tokens)
          4. 平台规范: 抖音/快手的内容政策 (~500 tokens)

        总输入: ~5700 tokens (典型场景)
        输出: ~800 tokens (审核报告 JSON)
        单次审核总消耗: ~6500 tokens
        """
        start = time.monotonic()
        review_id = f"qa-{int(time.time())}-{script_id}"

        # Step 1: 合规预检查（不消耗 API tokens）
        compliance_issues = self._check_compliance(script_text)

        # Step 2: 构造多模态消息体
        frame_count = len(video_frames) if video_frames else 0
        frame_tokens = frame_count * 500  # 每帧约 500 tokens

        logger.info(
            "[QAAgent] Reviewing asset bundle %s | script=%d chars | frames=%d | "
            "audio=%s | estimated_tokens=%d",
            review_id, len(script_text), frame_count,
            "yes" if audio_desc else "no",
            len(script_text) // 4 + frame_tokens + 700,
        )

        # 模拟多模态 API 调用
        # 真实实现: response = await openai_client.chat.completions.create(
        #     model=self.model,
        #     messages=[
        #         {"role": "system", "content": self._system_prompt},
        #         {"role": "user", "content": [
        #             {"type": "text", "text": script_text},
        #             *[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{f.base64_data[:100]}"}}
        #               for f in (video_frames or [])],
        #             {"type": "text", "text": f"Audio: {audio_desc}"},
        #         ]},
        #     ],
        # )
        await asyncio.sleep(0.6)  # 模拟审核延迟

        # Step 3: 模拟审核结果
        all_issues = compliance_issues.copy()
        all_issues.extend([
            QAIssue(
                severity="minor",
                category="pacing",
                description="开场段 (segment 1) 节奏偏慢，前15秒未出现 hook",
                suggested_fix="在前5秒加入悬念或视觉冲击，如直接展示使用前后对比",
                timestamp_range="00:00 - 00:15",
            ),
            QAIssue(
                severity="major",
                category="visual",
                description="产品演示段画面与台词不同步：台词提到'近距离看成分表'但画面是全景",
                suggested_fix="在 01:30-02:00 切换为 product-close-up 镜头",
                timestamp_range="01:30 - 02:00",
            ),
        ])

        # 计算维度评分
        dimensions = {
            "script_coherence": 0.85,
            "visual_appeal": 0.72,
            "audio_quality": 0.91 if audio_desc and audio_desc.speech_clarity_score > 0.8 else 0.65,
            "brand_safety": 0.60 if compliance_issues else 0.95,
            "conversion_potential": 0.78,
        }

        # 总分 = 加权平均
        weights = {
            "script_coherence": 0.20,
            "visual_appeal": 0.20,
            "audio_quality": 0.10,
            "brand_safety": 0.25,
            "conversion_potential": 0.25,
        }
        overall = sum(dimensions[k] * weights[k] for k in dimensions)

        # 判定是否通过
        critical_count = sum(1 for i in all_issues if i.severity == "critical")
        approved = overall >= self.approval_threshold and critical_count == 0

        result = QAResult(
            review_id=review_id,
            script_id=script_id,
            overall_score=round(overall, 3),
            dimensions=dimensions,
            issues_found=all_issues,
            approved=approved,
            revision_notes="" if approved else "请修复上述问题后重新提交审核",
        )

        elapsed = (time.monotonic() - start) * 1000
        result.review_time_ms = elapsed
        result.tokens_used = len(script_text) // 4 + frame_tokens + 700

        status = "APPROVED" if approved else "REJECTED"
        logger.info(
            "[QAAgent] Review %s: %s | score=%.3f | issues=%d (critical=%d) | %.0fms | %d tokens",
            review_id, status, overall, len(all_issues), critical_count,
            elapsed, result.tokens_used,
        )
        return result

    # ── Batch Review ──

    async def review_batch(
        self,
        asset_bundles: list[dict[str, Any]],
    ) -> list[QAResult]:
        """
        批量审核多个素材包。

        典型场景:
          - 100 个商品的脚本 + 视频帧 + 音频描述
          - 5 并发，每包 ~6500 tokens → 总计 ~650,000 tokens
          - 预计耗时: 100 / 5 * 0.6s ≈ 12 秒
        """
        logger.info("[QAAgent] Starting batch review: %d asset bundles", len(asset_bundles))
        total_start = time.monotonic()
        total_tokens = 0

        async def _guarded_review(bundle: dict) -> QAResult:
            async with self._semaphore:
                result = await self.review_asset_bundle(
                    script_text=bundle.get("script_text", ""),
                    script_id=bundle.get("script_id", "unknown"),
                    video_frames=bundle.get("video_frames"),
                    audio_desc=bundle.get("audio_desc"),
                    platform_guidelines=bundle.get("platform_guidelines", "douyin"),
                )
                nonlocal total_tokens
                total_tokens += result.tokens_used
                return result

        tasks = [_guarded_review(b) for b in asset_bundles]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        reviews: list[QAResult] = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                logger.error("[QAAgent] Review failed for bundle %d: %s", i, res)
            else:
                reviews.append(res)

        total_elapsed = (time.monotonic() - total_start) * 1000
        approved_count = sum(1 for r in reviews if r.approved)
        logger.info(
            "[QAAgent] Batch review complete: %d/%d bundles | approved=%d | "
            "rejected=%d | %.0fms | total_tokens=%d",
            len(reviews), len(asset_bundles), approved_count,
            len(reviews) - approved_count, total_elapsed, total_tokens,
        )
        return reviews
