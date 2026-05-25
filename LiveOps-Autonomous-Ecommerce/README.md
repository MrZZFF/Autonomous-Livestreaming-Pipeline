# LiveOps — Autonomous Ecommerce Livestream Pipeline

A production-grade skeleton for **multi-modal AI-powered e-commerce livestream content generation**. Built to demonstrate high-frequency Vision, Text, and Audio model API usage at scale.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Orchestrator (asyncio)                       │
│  Concurrent pipeline: N products × M images × K revision rounds    │
└────────┬───────────────────┬───────────────────┬────────────────────┘
         │                   │                   │
         ▼                   ▼                   ▼
  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  │  ScoutAgent   │   │ ScriptAgent  │   │   QAAgent    │
  │  (Vision API) │   │  (LLM Text)  │   │ (Multimodal) │
  │              │   │              │   │              │
  │ • Image →    │   │ • Long ctx   │   │ • Text review│
  │   structured │──▶│   script     │──▶│ • Frame audit│
  │   JSON       │   │   generation │   │ • Audio check│
  │ • Batch 200  │   │ • Iterative  │   │ • Compliance │
  │   concurrent │   │   revision   │   │   screening  │
  └──────────────┘   └──────────────┘   └──────┬───────┘
                                               │
                            QA feedback loop ◄──┘
                            (max 3 revisions)
```

## Multi-Modal Capabilities Demonstrated

| Capability | Agent | Model Type | Token Usage |
|---|---|---|---|
| Image understanding | ScoutAgent | Vision (GPT-4o) | ~2,150/product |
| Long-context text generation | ScriptAgent | Text (GPT-4o) | ~7,300/product |
| Cross-modal QA review | QAAgent | Vision + Text | ~6,500/product |
| Iterative revision | ScriptAgent | Text (GPT-4o) | ~4,800/revision |
| **Total per product** | | | **~20,750 tokens** |
| **200-product batch** | | | **~4,150,000 tokens** |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Single product demo
python orchestrator.py

# Batch processing (50 products)
python orchestrator.py --batch 50

# Batch processing (200 products — high token consumption)
python orchestrator.py --batch 200

# Verbose logging
python orchestrator.py --batch 10 -v
```

## Project Structure

```
LiveOps-Autonomous-Ecommerce/
├── agents/
│   ├── __init__.py          # Agent module exports
│   ├── scout_agent.py       # Vision-based product image analysis
│   ├── script_agent.py      # Livestream script generation (long-context)
│   └── qa_agent.py          # Multi-modal content QA & compliance review
├── configs/
│   └── prompts.yaml         # System prompts for all agents
├── generated_assets/        # Output directory for generated content
├── orchestrator.py          # Main pipeline orchestrator (asyncio)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Key Design Decisions

1. **Async-first**: All agent calls use `asyncio` with semaphore-controlled concurrency to maximize throughput while respecting API rate limits.

2. **Prompt centralization**: All system prompts live in `configs/prompts.yaml` for rapid A/B testing without code changes.

3. **Revision loop**: The QA agent drives iterative improvement — scripts that fail compliance or quality checks are automatically revised (up to 3 rounds).

4. **Structured I/O**: Every agent produces typed dataclasses, ensuring clean data flow between pipeline stages.

5. **Compliance pre-screening**: Before consuming API tokens, the QA agent runs regex-based forbidden-word detection to catch obvious violations cheaply.

## Scaling to Production

This skeleton demonstrates the API consumption patterns needed to process **10,000+ products/day**:

- **Vision API**: 10,000 products × 3 images × 2,150 tokens = **64.5M vision tokens/day**
- **Text API**: 10,000 products × (7,300 + 6,500 + 4,800) tokens = **186M text tokens/day**
- **Total**: ~**250M tokens/day** across Vision and Text models

This level of consumption requires dedicated API quota allocation from model providers.
