#!/usr/bin/env python3
"""
A-GELiP: Autonomous E-commerce Livestreaming & Asset Pipeline
Streamlit interactive dashboard for multi-modal agentic content generation.
"""

import asyncio
import json
import time
from pathlib import Path

import streamlit as st
import yaml

# ── Page Config ──
st.set_page_config(
    page_title="A-GELiP Dashboard",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load prompts from configs/prompts.yaml ──
PROMPTS_PATH = Path(__file__).parent / "configs" / "prompts.yaml"
PROMPTS = {}
if PROMPTS_PATH.exists():
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        PROMPTS = yaml.safe_load(f)

# ── Custom CSS ──
st.markdown("""
<style>
    /* Global font & spacing */
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }

    /* Header */
    .agelip-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .agelip-header h1 {
        color: #fff;
        font-size: 1.65rem;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .agelip-header p {
        color: #a0a0c0;
        font-size: 0.88rem;
        margin: 0;
    }

    /* Metric cards */
    .metric-row {
        display: flex;
        gap: 0.8rem;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        flex: 1;
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .label {
        color: #8888aa;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }
    .metric-card .value {
        color: #e0e0ff;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .metric-card .delta {
        font-size: 0.72rem;
        margin-top: 0.2rem;
    }
    .metric-card .delta.up { color: #4ade80; }
    .metric-card .delta.down { color: #f87171; }

    /* Agent columns */
    .agent-panel {
        background: #12122a;
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 1.2rem;
        min-height: 520px;
    }
    .agent-panel h3 {
        color: #c0c0ff;
        font-size: 0.95rem;
        margin: 0 0 0.6rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #2a2a4a;
    }
    .agent-badge {
        display: inline-block;
        font-size: 0.65rem;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin-left: 0.4rem;
        font-weight: 600;
        vertical-align: middle;
    }
    .badge-vision { background: #3b2f6e; color: #a78bfa; }
    .badge-text   { background: #1e3a2f; color: #6ee7b7; }
    .badge-multi  { background: #3a2f1e; color: #fbbf24; }

    /* Feature chips */
    .feature-chip {
        display: inline-block;
        background: #1e1e3a;
        border: 1px solid #3a3a6a;
        color: #b0b0e0;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-size: 0.78rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }

    /* QA score bar */
    .qa-bar-container {
        background: #1a1a2e;
        border-radius: 6px;
        overflow: hidden;
        height: 8px;
        margin: 0.3rem 0 0.6rem 0;
    }
    .qa-bar-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.4s ease;
    }

    /* Script segment */
    .script-seg {
        background: #16162e;
        border-left: 3px solid #4ade80;
        padding: 0.6rem 0.8rem;
        margin: 0.5rem 0;
        border-radius: 0 6px 6px 0;
    }
    .script-seg .seg-title {
        color: #4ade80;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .script-seg .seg-body {
        color: #b0b0d0;
        font-size: 0.78rem;
        line-height: 1.5;
    }

    /* QA issue card */
    .qa-issue {
        background: #1a1424;
        border-left: 3px solid #f59e0b;
        padding: 0.5rem 0.7rem;
        margin: 0.4rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.78rem;
        color: #c0b080;
    }
    .qa-issue.critical { border-left-color: #ef4444; color: #f0a0a0; }
    .qa-issue.minor    { border-left-color: #3b82f6; color: #90b0e0; }

    /* Generate button override */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: #fff;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2.5rem;
        font-weight: 700;
        font-size: 0.95rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PRODUCT DATA
# ══════════════════════════════════════════════

PRODUCTS = {
    "Pet Fountain": {
        "category": "Pet Supplies",
        "image_url": "https://images.unsplash.com/photo-1583337130417-13571f6b5a3b?w=600&q=80",
        "features": [
            "Wireless Pump", "Triple Filtration", "2L Capacity",
            "Whisper-Quiet <30dB", "LED Water Level", "BPA-Free Tritan",
            "App-Connected", "72h Battery Backup",
        ],
        "scout_analysis": {
            "product_category": "pet_electronics",
            "visual_style": "minimalist-tech",
            "target_demographic": "Pet owners, 25-45, urban apartment dwellers who prioritize pet health",
            "color_palette": ["#E8F4FD", "#2196F3", "#FFFFFF", "#607D8B"],
            "quality_score": 0.91,
            "confidence": 0.94,
        },
        "script_segments": [
            {
                "name": "Hook — 痛点引爆",
                "duration": "90s",
                "icon": "🔥",
                "narration": (
                    "家人们，你们有没有发现你家猫主子最近喝水越来越少？\n\n"
                    "猫咪天性不爱喝死水——碗里的水放了一天它根本不碰。"
                    "但你打开水龙头，它马上就凑过去舔。为什么？因为猫天生追逐流动的水！\n\n"
                    "今天给大家带来的这个东西，彻底解决了我家三只猫的喝水问题。"
                    "先不说是什么，你们看这个出水量——是不是跟山泉一样？\n\n"
                    "想知道的扣个1！"
                ),
                "on_screen": "🐱 你家猫还在喝“死水”？",
                "interaction": "弹幕: 扣1想知道",
            },
            {
                "name": "痛点深挖 — 数据冲击",
                "duration": "120s",
                "icon": "📊",
                "narration": (
                    "先给大家看一组数据——\n\n"
                    "猫咪每天需要摄入每公斤体重40-60ml的水。"
                    "一只5公斤的猫，每天至少要喝200ml。但据统计，超过70%的家猫饮水不足！\n\n"
                    "饮水不足的后果是什么？肾脏疾病、尿路结石、膀胱炎——"
                    "这些病治起来动辄几千上万，而且猫咪受罪啊！\n\n"
                    "我之前也是，买了个普通水碗，猫根本不喝。"
                    "后来换了这个，第一天我就惊了——三只猫排队喝！"
                ),
                "on_screen": "⚠️ 70%家猫饮水不足 | 肾病风险↑300%",
                "interaction": "弹幕: 你家猫一天喝多少水？",
            },
            {
                "name": "产品演示 — 核心卖点",
                "duration": "180s",
                "icon": "🔬",
                "narration": (
                    "来，家人们近距离看——\n\n"
                    "【卖点1: 无线水泵】\n"
                    "传统饮水机都是有线的，猫一咬线就完蛋。这个是完全无线的！"
                    "水泵内置在水箱里，没有任何外露电线。养猫的都知道这有多重要。\n\n"
                    "【卖点2: 三重过滤】\n"
                    "你们看这个滤芯——第一层PP棉过滤毛发杂质，"
                    "第二层活性炭去除氯气和异味，第三层离子交换树脂软化水质。"
                    "出来的水比你喝的瓶装水还干净！\n\n"
                    "【卖点3: 超静音 <30dB】\n"
                    "这是最关键的！你们听——（把饮水机贴近麦克风）"
                    "听到了吗？几乎没声音！30分贝以下，比你家冰箱还安静。"
                    "猫咪最怕噪音，太吵的饮水机它们根本不敢靠近。\n\n"
                    "【卖点4: 2L大容量】\n"
                    "2升水箱，一只猫可以用5-7天不用加水。"
                    "出差、旅游完全不用担心。而且有LED水位灯，红了就知道该加水了。"
                ),
                "on_screen": "✅ 无线 | 三重过滤 | <30dB | 2L大容量",
                "interaction": "弹幕: 扣'静音'看分贝实测",
            },
            {
                "name": "社会证明 — 口碑轰炸",
                "duration": "120s",
                "icon": "⭐",
                "narration": (
                    "不是我一个人说好——你们看这些评价：\n\n"
                    "「买了三个月，我家布偶从每天喝50ml变成喝200ml，"
                    "去体检医生都说肾脏指标好了很多」——来自北京的猫友\n\n"
                    "「之前买了某大牌饮水机，声音太大猫不敢靠近。"
                    "换了这个之后第一天就开始喝了」——来自上海的猫友\n\n"
                    "「出差5天回来水还剩一半，过滤芯也干净，太省心了」——来自广州的猫友\n\n"
                    "这个产品在某猫上已经卖了8万台，好评率99.2%！"
                    "而且复购率达到了35%——买了一个觉得好，又买一个放卧室。"
                ),
                "on_screen": "⭐ 80,000+ 已售 | 好评率 99.2% | 复购 35%",
                "interaction": "弹幕: 买过的扣'真香'",
            },
            {
                "name": "价格锚定 — 逼单CTA",
                "duration": "150s",
                "icon": "🚨",
                "narration": (
                    "好了家人们，价格来了——\n\n"
                    "这个饮水机某猫旗舰店日常价299，活动价269。\n\n"
                    "今天在我直播间，我跟品牌方谈了整整两周的价格——\n"
                    "最终拿到了什么价？\n\n"
                    "199！对，你没听错，199！直降100块！\n\n"
                    "而且！前200名下单的家人，额外送两个替换滤芯——"
                    "一个滤芯39块，两个就是78块，等于你花199拿到了376块的东西！\n\n"
                    "3、2、1——上链接！\n\n"
                    "手慢无！拍到的扣'拍了'，我看看有多少幸运儿！"
                    "没拍到的也别急，我让助理再加100单——但是价格只有这一场！"
                ),
                "on_screen": "🚨 限时199（省100）| 前200名送2滤芯 | 3-2-1上链接！",
                "interaction": "弹幕: 扣'拍了' | 扣'加单'",
            },
        ],
        "qa_review": {
            "overall_score": 0.887,
            "dimensions": {
                "Visual Match": 0.92,
                "Script Clarity": 0.90,
                "Audio Quality": 0.88,
                "Brand Safety": 0.95,
                "Conversion Potential": 0.82,
            },
            "issues": [
                {
                    "severity": "major",
                    "category": "Visual-Script Sync",
                    "desc": "Segment 3 mentions 'put the fountain close to the mic' for noise demo, but the camera is on wide shot. Need close-up + audio capture.",
                    "fix": "Switch to close-up camera at 03:30 with directional mic pointed at the pump.",
                    "ts": "03:30 - 04:00",
                },
                {
                    "severity": "minor",
                    "category": "Pacing",
                    "desc": "Segment 2 data section may lose casual viewers. The '70%' stat is impactful but delivery is too lecture-like.",
                    "fix": "Add a visual counter animation on screen. Show a cat slowly dehydrating (tasteful, not graphic).",
                    "ts": "01:30 - 02:30",
                },
                {
                    "severity": "minor",
                    "category": "Compliance",
                    "desc": "Claim 'cleaner than bottled water' needs substantiation or should be softened to 'filtered to a high standard'.",
                    "fix": "Replace with: 'passes through a professional-grade 3-stage filtration system'.",
                    "ts": "03:15",
                },
            ],
            "approved": False,
            "revision_note": "Address the visual-script sync issue in Segment 3 and soften the water quality claim. Re-submit for final review.",
        },
        "tokens": {"scout": 2180, "script": 7450, "qa": 6620, "revision": 4900},
    },
    "Yoga Mat": {
        "category": "Fitness",
        "image_url": "https://images.unsplash.com/photo-1601925260368-ae2f83cf8b7f?w=600&q=80",
        "features": [
            "6mm Thickness", "Natural Rubber", "Anti-Slip Grid",
            "Alignment Lines", "Eco-Certified", "Carry Strap Included",
            "Sweat-Resistant Surface", "183cm × 68cm",
        ],
        "scout_analysis": {
            "product_category": "fitness_equipment",
            "visual_style": "earthy-organic",
            "target_demographic": "Yoga practitioners, 22-40, health-conscious, prefer eco-friendly products",
            "color_palette": ["#8B7355", "#F5F0E8", "#4A6741", "#FFFFFF"],
            "quality_score": 0.89,
            "confidence": 0.91,
        },
        "script_segments": [
            {
                "name": "Hook — 场景代入",
                "duration": "90s",
                "icon": "🧘",
                "narration": (
                    "练瑜伽最崩溃的是什么？\n\n"
                    "不是体式做不到位，而是——做到一半手滑了！"
                    "下犬式的时候手一滑，脸直接砸垫子上，你们有没有这种经历？\n\n"
                    "我之前用的那张垫子，出了汗就跟溜冰场一样。"
                    "直到我换了这张垫子，我才知道什么叫'稳如磐石'。\n\n"
                    "想看演示的扣1！"
                ),
                "on_screen": "🧘 你的瑜伽垫，够稳吗？",
                "interaction": "弹幕: 扣1看防滑演示",
            },
            {
                "name": "痛点深挖 — 安全警示",
                "duration": "100s",
                "icon": "⚠️",
                "narration": (
                    "家人们，瑜伽垫不是越便宜越好——\n\n"
                    "市面上几十块的瑜伽垫，90%是PVC材质。"
                    "你知道PVC加热后会释放什么吗？邻苯二甲酸酯——一种环境激素！\n\n"
                    "练瑜伽本来是为了健康，结果你每天趴在一张释放有害物质的垫子上？\n\n"
                    "而且PVC垫子的防滑性极差，出汗后极易打滑受伤。"
                    "我见过太多人因为垫子打滑扭到手腕、磕到下巴的案例了。"
                ),
                "on_screen": "❌ PVC垫: 有害物质 + 打滑风险",
                "interaction": "弹幕: 你用的什么材质的垫子？",
            },
            {
                "name": "产品演示 — 核心卖点",
                "duration": "200s",
                "icon": "🔬",
                "narration": (
                    "这张垫子，从里到外都是讲究——\n\n"
                    "【卖点1: 天然橡胶基底】\n"
                    "用的是泰国进口天然橡胶，不是合成橡胶。"
                    "你们闻——（凑近垫子）没有任何刺鼻气味。"
                    "天然橡胶的抓地力是PVC的3倍以上。\n\n"
                    "【卖点2: 独家防滑网格纹路】\n"
                    "表面这层不是普通的磨砂，而是微米级防滑网格。"
                    "来，我现在手沾水，你们看——（手掌按在垫子上倾斜）"
                    "看到了吗？完全不滑！这个纹路的设计原理是利用微沟槽排水。\n\n"
                    "【卖点3: 体位对齐线】\n"
                    "垫子上这些线不是装饰——这是专业的体位对齐引导线。"
                    "初学者最头疼的就是手脚放不对位置，有了这些线，"
                    "你的下犬式、战士一式都能精准对齐，练起来事半功倍。\n\n"
                    "【卖点4: 6mm黄金厚度】\n"
                    "为什么是6mm？太薄（3-4mm）关节疼，太厚（8mm以上）站不稳。"
                    "6mm是关节保护和平衡感的最佳平衡点。专业瑜伽老师都推荐这个厚度。"
                ),
                "on_screen": "✅ 天然橡胶 | 防滑网格 | 对齐线 | 6mm黄金厚度",
                "interaction": "弹幕: 扣'防滑'看湿手测试",
            },
            {
                "name": "社会证明",
                "duration": "100s",
                "icon": "⭐",
                "narration": (
                    "这个品牌在瑜伽圈已经很有名了——\n\n"
                    "国内头部瑜伽培训机构XX瑜伽的指定教学用垫。"
                    "小红书上搜这个品牌名，有超过1万篇真实测评。\n\n"
                    "给你们看几条高赞评价：\n"
                    "「用了两年了，表面纹路几乎没有磨损，太耐用了」\n"
                    "「Ashtanga练习者的福音，出汗越多越稳」\n"
                    "「终于不用担心做轮式的时候手滑了」\n\n"
                    "某猫瑜伽垫类目销量TOP 3，好评率98.7%。"
                ),
                "on_screen": "⭐ 小红书10,000+测评 | 某猫TOP 3 | 好评 98.7%",
                "interaction": "弹幕: 练瑜伽的扣'Namaste'",
            },
            {
                "name": "逼单CTA",
                "duration": "130s",
                "icon": "🚨",
                "narration": (
                    "价格来了——\n\n"
                    "天然橡胶瑜伽垫，市面上品质差不多的，基本都在300-500块。\n"
                    "这个品牌的官方定价是359。\n\n"
                    "今天直播间独家价：189！\n\n"
                    "而且送你一个价值69块的麂皮绒擦拭巾 + 收纳绑带。"
                    "等于189块拿到了428块的东西！\n\n"
                    "注意——天然橡胶垫是有使用寿命的，品牌方每年就产这么多。"
                    "这批是今年最后一批库存，卖完就要等明年了。\n\n"
                    "3、2、1——上链接！手慢无！"
                ),
                "on_screen": "🚨 限时189（省170）| 送擦拭巾+绑带 | 最后库存！",
                "interaction": "弹幕: 扣'拍了'",
            },
        ],
        "qa_review": {
            "overall_score": 0.912,
            "dimensions": {
                "Visual Match": 0.95,
                "Script Clarity": 0.93,
                "Audio Quality": 0.86,
                "Brand Safety": 0.94,
                "Conversion Potential": 0.88,
            },
            "issues": [
                {
                    "severity": "minor",
                    "category": "Visual",
                    "desc": "Product image shows a single color variant. Script should mention or the frame should display all 6 available colors to avoid exchange/return confusion.",
                    "fix": "Add a 5-second color palette display at the start of Segment 3.",
                    "ts": "02:50 - 02:55",
                },
                {
                    "severity": "minor",
                    "category": "Pacing",
                    "desc": "Segment 2 (safety warning) risks sounding preachy. Tone down the environmental hormone phrasing — it may trigger platform content filters.",
                    "fix": "Reframe as: 'some low-quality mats may contain additives that cause skin sensitivity'.",
                    "ts": "01:30 - 02:10",
                },
            ],
            "approved": True,
            "revision_note": "Minor issues noted but within acceptable threshold. Approved for production with optional polish.",
        },
        "tokens": {"scout": 2050, "script": 7180, "qa": 6440, "revision": 0},
    },
    "LED Desk Lamp": {
        "category": "Home Office",
        "image_url": "https://images.unsplash.com/photo-1507473885765-e6ed057ab6fe?w=600&q=80",
        "features": [
            "1200 Lux Brightness", "5 Color Temperatures", "Wireless Charger Base",
            "45min Pomodoro Timer", "USB-C PD", "Memory Function",
            "Flicker-Free Driver", "Adjustable Gooseneck",
        ],
        "scout_analysis": {
            "product_category": "home_office_electronics",
            "visual_style": "tech-premium",
            "target_demographic": "Remote workers, students, 20-35, who value aesthetics and productivity tools",
            "color_palette": ["#1A1A2E", "#E0E0E0", "#6C63FF", "#FFFFFF"],
            "quality_score": 0.93,
            "confidence": 0.92,
        },
        "script_segments": [
            {
                "name": "Hook — 场景共鸣",
                "duration": "80s",
                "icon": "💡",
                "narration": (
                    "在家办公的朋友们，你们有没有这种感觉——\n\n"
                    "晚上加班到11点，盯着屏幕眼睛酸得要命，"
                    "脖子也僵了，手机还没电了，到处找充电线……\n\n"
                    "如果有一盏灯，能调色温、能充电、还能提醒你休息，"
                    "是不是直接把你的桌面幸福感拉满？\n\n"
                    "今天这盏灯，就是为你们准备的。"
                ),
                "on_screen": "💡 你的桌面，缺一盏'对的灯'",
                "interaction": "弹幕: 在家办公的扣1",
            },
            {
                "name": "痛点分析",
                "duration": "100s",
                "icon": "😤",
                "narration": (
                    "市面上90%的台灯有三个致命问题——\n\n"
                    "第一，频闪。你用手机摄像头对着灯看一下，"
                    "如果画面在闪，说明这灯在以每秒上百次的频率闪烁。"
                    "你看不到，但你的视网膜感受得到。长期用下来，视力下降、偏头痛。\n\n"
                    "第二，色温不可调。白天需要冷白光提神，晚上需要暖黄光助眠。"
                    "但大部分台灯就一个色温，根本没法适应。\n\n"
                    "第三，桌面太乱。灯是灯，充电器是充电器，计时器是计时器——"
                    "三样东西占半个桌面。"
                ),
                "on_screen": "❌ 频闪 | 色温固定 | 桌面混乱",
                "interaction": "弹幕: 你桌面现在几样东西？",
            },
            {
                "name": "产品演示",
                "duration": "200s",
                "icon": "🔬",
                "narration": (
                    "这盏灯，一灯解决三个问题——\n\n"
                    "【卖点1: 无频闪驱动】\n"
                    "用的是恒流驱动芯片，从源头消除频闪。"
                    "我现在用手机摄像头对着它拍——你们看，画面完全不闪。"
                    "这是真正护眼的光。\n\n"
                    "【卖点2: 五档色温无级调光】\n"
                    "从2700K暖黄到6500K冷白，五档色温任意切换。"
                    "亮度也是无级调节的。而且有记忆功能——"
                    "关灯再开，自动恢复上次的设置。\n\n"
                    "【卖点3: 底座无线充电】\n"
                    "灯的底座同时是一个15W无线充电板！"
                    "手机往上一放就开始充。支持所有Qi协议设备。"
                    "而且底座还有一个USB-C PD口，可以给笔记本供电。"
                    "一根线解决灯+手机+笔记本三样充电需求。\n\n"
                    "【卖点4: 番茄钟计时器】\n"
                    "灯柱上有一个隐藏的45分钟倒计时。"
                    "按一下开始计时，到了45分钟灯会缓慢闪烁3次提醒你休息。"
                    "这个设计太适合需要长时间专注的人了。"
                ),
                "on_screen": "✅ 无频闪 | 5色温 | 无线充电 | 番茄钟",
                "interaction": "弹幕: 扣'充电'看无线充电演示",
            },
            {
                "name": "社会证明",
                "duration": "90s",
                "icon": "⭐",
                "narration": (
                    "这盏灯在数码圈已经火了——\n\n"
                    "B站上有个UP主做了一期台灯横评，"
                    "测了20盏台灯的频闪、色温、显色指数，"
                    "这盏综合评分第一。\n\n"
                    "知乎'2024年最值得买的台灯'话题下，高赞回答80%推荐了它。\n\n"
                    "某东累计评价12万+，好评率98.9%。"
                    "关键词云排第一的是'后悔没早买'。"
                ),
                "on_screen": "⭐ B站横评第一 | 知乎高赞 | 某东12万+好评",
                "interaction": "弹幕: 用过的扣'后悔没早买'",
            },
            {
                "name": "逼单CTA",
                "duration": "130s",
                "icon": "🚨",
                "narration": (
                    "这盏灯的配置如果放在飞利浦、松下这些大牌上，至少卖500+。\n\n"
                    "品牌官方定价399，某东活动价349。\n\n"
                    "今天直播间：249！直降150！\n\n"
                    "前100名再送一个价值59块的磁吸式手机支架——"
                    "夹在灯柱上，视频会议的时候直接用，解放双手。\n\n"
                    "在家办公的家人们，这盏灯真的能提升你的桌面幸福感。\n\n"
                    "3、2、1——上链接！\n"
                    "拍到的扣'拍了'！"
                ),
                "on_screen": "🚨 限时249（省150）| 前100送手机支架",
                "interaction": "弹幕: 扣'拍了'",
            },
        ],
        "qa_review": {
            "overall_score": 0.865,
            "dimensions": {
                "Visual Match": 0.88,
                "Script Clarity": 0.91,
                "Audio Quality": 0.85,
                "Brand Safety": 0.90,
                "Conversion Potential": 0.79,
            },
            "issues": [
                {
                    "severity": "major",
                    "category": "Visual-Script Sync",
                    "desc": "Segment 3 demonstrates wireless charging but the product image doesn't clearly show the charging pad area. Need a dedicated close-up frame.",
                    "fix": "Add a top-down close-up frame at 04:20 showing phone placed on the base with charging indicator.",
                    "ts": "04:10 - 04:40",
                },
                {
                    "severity": "minor",
                    "category": "Conversion",
                    "desc": "The B站 UP主 reference is vague ('有个UP主'). Specificity builds trust. Either name the creator or remove the claim.",
                    "fix": "Replace with: 'B站科技区百万粉UP主XXX的台灯横评中...' or generalize to '多个专业横评中综合评分领先'.",
                    "ts": "05:00 - 05:20",
                },
                {
                    "severity": "minor",
                    "category": "Compliance",
                    "desc": "'护眼' claim requires supporting evidence (e.g., IEC 62471 certification). Add a qualification.",
                    "fix": "Add: '通过IEC 62471无蓝光危害认证' on-screen text during the flicker-free demo.",
                    "ts": "03:15",
                },
            ],
            "approved": False,
            "revision_note": "Visual-script sync issue and compliance qualification needed. Revise Segment 3 and re-submit.",
        },
        "tokens": {"scout": 2210, "script": 7380, "qa": 6550, "revision": 4850},
    },
    "Portable Blender": {
        "category": "Kitchen",
        "image_url": "https://images.unsplash.com/photo-1570696516188-ade862b9f54b?w=600&q=80",
        "features": [
            "300W Motor", "6 Blades Stainless Steel", "600ml Tritan Cup",
            "USB-C Rechargeable", "20 Blends Per Charge", "Self-Cleaning Mode",
            "BPA-Free", "Ice-Crushing Capable",
        ],
        "scout_analysis": {
            "product_category": "kitchen_appliance",
            "visual_style": "vibrant-fresh",
            "target_demographic": "Health-conscious young adults, 18-35, gym-goers, office workers who make smoothies",
            "color_palette": ["#FF6B6B", "#FFE66D", "#FFFFFF", "#4ECDC4"],
            "quality_score": 0.87,
            "confidence": 0.90,
        },
        "script_segments": [
            {
                "name": "Hook — 欲望激发",
                "duration": "80s",
                "icon": "🥤",
                "narration": (
                    "每天早上一杯鲜榨果汁，是很多人想做但做不到的事——\n\n"
                    "因为传统榨汁机太大了，洗起来麻烦，榨一次果汁要15分钟。"
                    "上班族谁有这个时间？\n\n"
                    "但如果我告诉你，有一个杯子大小的榨汁机，"
                    "放水果进去，按一下，30秒出汁，喝完水一冲就干净呢？\n\n"
                    "想看的扣1！"
                ),
                "on_screen": "🥤 30秒鲜榨，喝完即走",
                "interaction": "弹幕: 扣1",
            },
            {
                "name": "痛点深挖",
                "duration": "100s",
                "icon": "😩",
                "narration": (
                    "你们有没有买过那种便宜的便携榨汁机？\n\n"
                    "刀片转速不够，打个苹果都打不碎，出来的果汁全是颗粒感。"
                    "打冰块？想都别想。\n\n"
                    "还有更坑的——用两次电机就烧了。"
                    "充电口是Micro USB的，充一晚上只能用一次。\n\n"
                    "我之前买过三个便携榨汁机，全踩坑了。"
                    "直到遇到这个，我才知道什么叫'真·便携榨汁'。"
                ),
                "on_screen": "❌ 打不碎 | 续航差 | 容易坏",
                "interaction": "弹幕: 踩过坑的扣2",
            },
            {
                "name": "产品演示",
                "duration": "200s",
                "icon": "🔬",
                "narration": (
                    "来，现场给你们演示——\n\n"
                    "【卖点1: 300W大功率 + 6叶刀片】\n"
                    "普通便携榨汁机是4叶刀片、100W功率。"
                    "这个是6叶304不锈钢刀片，300W纯铜电机。"
                    "我现在往里面加冰块——你们看——（按下按钮）"
                    "10秒！冰块直接变冰沙！这个功率打水果根本不在话下。\n\n"
                    "【卖点2: 一次充电打20杯】\n"
                    "USB-C快充，充一次可以打20杯果汁。"
                    "出差一周，每天早上一杯，充一次就够了。\n\n"
                    "【卖点3: 自清洁模式】\n"
                    "喝完果汁最烦的是什么？洗杯子！"
                    "这个杯子加半杯水，按两下启动自清洁模式，"
                    "30秒高速旋转冲洗，倒掉就干净了。全程不用手洗。\n\n"
                    "【卖点4: 600ml Tritan杯体】\n"
                    "Tritan材质，不是普通塑料——欧美婴幼儿用品指定材质。"
                    "耐高温、不含BPA、抗摔。600ml容量刚好一杯大杯果汁。"
                ),
                "on_screen": "✅ 300W | 6叶刀片 | 20杯续航 | 自清洁",
                "interaction": "弹幕: 扣'冰沙'看打冰块",
            },
            {
                "name": "社会证明",
                "duration": "90s",
                "icon": "⭐",
                "narration": (
                    "这个品牌在便携榨汁机领域已经是头部了——\n\n"
                    "抖音话题#XX榨汁机 播放量超过3亿。"
                    "小红书上有5万+篇真实笔记。\n\n"
                    "给你们看几条评价：\n"
                    "「每天早上打一杯香蕉蓝莓奶昔带到公司，同事都馋哭了」\n"
                    "「健身房练完直接打一杯蛋白粉+香蕉，太方便了」\n"
                    "「用了半年了，刀片还是很锋利，电机没有衰减」\n\n"
                    "全平台累计销量超过50万台。"
                ),
                "on_screen": "⭐ 抖音3亿播放 | 50万+已售 | 小红书5万+笔记",
                "interaction": "弹幕: 打过果汁的扣'🥤'",
            },
            {
                "name": "逼单CTA",
                "duration": "120s",
                "icon": "🚨",
                "narration": (
                    "300W的便携榨汁机，市面上基本都在200-300块。\n\n"
                    "品牌定价259，某东日常价229。\n\n"
                    "今天直播间：139！\n\n"
                    "而且送一个替换杯盖 + 清洁刷 + 便携袋。"
                    "等于你花139块拿到了一整套便携果汁装备。\n\n"
                    "夏天要到了，每天一杯鲜榨果汁，比外面买的健康10倍、便宜10倍。\n\n"
                    "3、2、1——上链接！\n"
                    "拍到的扣'拍了'！手慢无！"
                ),
                "on_screen": "🚨 限时139（省120）| 送替换杯盖+清洁刷",
                "interaction": "弹幕: 扣'拍了'",
            },
        ],
        "qa_review": {
            "overall_score": 0.901,
            "dimensions": {
                "Visual Match": 0.90,
                "Script Clarity": 0.92,
                "Audio Quality": 0.89,
                "Brand Safety": 0.93,
                "Conversion Potential": 0.87,
            },
            "issues": [
                {
                    "severity": "minor",
                    "category": "Pacing",
                    "desc": "The ice-crushing demo in Segment 3 is the strongest selling point but is buried in the middle. Consider moving it earlier for maximum impact.",
                    "fix": "Swap with 'self-cleaning' — lead with the most visually impressive feature.",
                    "ts": "03:40 - 04:00",
                },
                {
                    "severity": "minor",
                    "category": "Compliance",
                    "desc": "抖音话题播放量 claim (3亿) should be verified before broadcast. If using a rounded number, add 'approximately'.",
                    "fix": "Change to '话题播放量约3亿' or verify exact number.",
                    "ts": "06:00",
                },
            ],
            "approved": True,
            "revision_note": "Minor issues only. Approved for production. Optional: reorder Segment 3 features for better pacing.",
        },
        "tokens": {"scout": 2100, "script": 7280, "qa": 6380, "revision": 0},
    },
    "Noise Cancelling Earbuds": {
        "category": "Audio",
        "image_url": "https://images.unsplash.com/photo-1590658268037-6bf12f032f55?w=600&q=80",
        "features": [
            "42dB ANC Depth", "Bluetooth 5.3", "10mm Dynamic Driver",
            "6h Playtime (ANC On)", "30h with Case", "IPX5 Water Resistant",
            "Low Latency 48ms Game Mode", "Transparency Mode",
        ],
        "scout_analysis": {
            "product_category": "consumer_audio",
            "visual_style": "sleek-tech",
            "target_demographic": "Commuters, gamers, music lovers, 18-40, seeking premium audio at mid-range price",
            "color_palette": ["#0D0D0D", "#C0C0C0", "#6366F1", "#FFFFFF"],
            "quality_score": 0.90,
            "confidence": 0.93,
        },
        "script_segments": [
            {
                "name": "Hook — 体验冲击",
                "duration": "80s",
                "icon": "🎧",
                "narration": (
                    "你们坐地铁的时候，有没有试过那种——\n\n"
                    "耳机开着最大音量，还是能听到旁边大爷刷抖音的声音？\n\n"
                    "那是因为你的耳机没有降噪。"
                    "今天这个耳机，戴上之后整个世界都安静了。"
                    "我现在就戴着它，你们听我说话是不是很清楚？"
                    "但其实我旁边有人在装修——你们完全听不到对吧？\n\n"
                    "想感受的扣1！"
                ),
                "on_screen": "🎧 戴上它，世界安静了",
                "interaction": "弹幕: 扣1",
            },
            {
                "name": "痛点分析",
                "duration": "100s",
                "icon": "😤",
                "narration": (
                    "降噪耳机这个品类，两极分化特别严重——\n\n"
                    "苹果AirPods Pro，2000多块。索尼WF-1000XM5，1800。"
                    "降噪确实好，但价格也确实劝退。\n\n"
                    "便宜的呢？百元档的所谓'降噪耳机'，"
                    "99%只是物理隔音+一点点主动降噪算法，"
                    "降噪深度可能就10-15dB，几乎没有体感。\n\n"
                    "有没有一款降噪深度真正够用、但价格只要大牌三分之一的？"
                ),
                "on_screen": "❌ 大牌2000+ | 百元档形同虚设",
                "interaction": "弹幕: 你用什么耳机？",
            },
            {
                "name": "产品演示",
                "duration": "200s",
                "icon": "🔬",
                "narration": (
                    "这款耳机的降噪深度是42dB——什么概念？\n\n"
                    "AirPods Pro 2的降噪深度是48dB，这款42dB。"
                    "差距只有6dB，人耳几乎感知不到。但价格只有AirPods的五分之一。\n\n"
                    "【卖点1: 42dB混合主动降噪】\n"
                    "前后双馈麦克风，实时采集环境噪音并生成反向声波抵消。"
                    "地铁、飞机、办公室——三个场景实测，效果肉眼可见。\n\n"
                    "【卖点2: 10mm复合振膜】\n"
                    "音质不是那种'嗡嗡嗡'的廉价低音。"
                    "这个用的是LCP液晶高分子振膜，高频透亮、低频下潜深。"
                    "听人声特别清晰，适合播客和有声书。\n\n"
                    "【卖点3: 48ms游戏模式】\n"
                    "三击右耳进入游戏模式，延迟降到48ms。"
                    "吃鸡的时候脚步声和画面完全同步，不会出现'听到声音人已经到面前了'的尴尬。\n\n"
                    "【卖点4: 30小时总续航】\n"
                    "单次6小时（ANC开启），配合充电盒30小时。"
                    "一天通勤2小时，两周充一次电。"
                ),
                "on_screen": "✅ 42dB ANC | 10mm LCP振膜 | 48ms游戏模式 | 30h续航",
                "interaction": "弹幕: 扣'降噪'听对比",
            },
            {
                "name": "社会证明",
                "duration": "90s",
                "icon": "⭐",
                "narration": (
                    "这款耳机在数码圈的口碑非常好——\n\n"
                    "什么值得买上评分9.1（满分10），同价位第一。"
                    "知乎'500元以内最好的降噪耳机'话题下，高赞回答基本都有它。\n\n"
                    "给你们看几条真实评价：\n"
                    "「出差飞机上用了，降噪效果不输我之前的索尼」\n"
                    "「打手游终于不用开外放了，室友表示感谢」\n"
                    "「通勤神器，地铁上听播客完全不受干扰」\n\n"
                    "全平台销量突破30万副。"
                ),
                "on_screen": "⭐ 什么值得买9.1分 | 30万+已售",
                "interaction": "弹幕: 用过的扣'真香'",
            },
            {
                "name": "逼单CTA",
                "duration": "130s",
                "icon": "🚨",
                "narration": (
                    "42dB降噪深度的耳机，大牌要1500-2000。\n\n"
                    "这款官方定价499，某东活动价449。\n\n"
                    "今天直播间：299！\n\n"
                    "前150名送一个价值79块的硅胶耳塞套套装（6对不同尺寸）"
                    "+ 一个耳机收纳包。\n\n"
                    "299块，42dB降噪，这个性价比我真的找不到第二家了。\n\n"
                    "3、2、1——上链接！\n"
                    "拍到的扣'拍了'！"
                ),
                "on_screen": "🚨 限时299（省200）| 前150送耳塞套+收纳包",
                "interaction": "弹幕: 扣'拍了'",
            },
        ],
        "qa_review": {
            "overall_score": 0.878,
            "dimensions": {
                "Visual Match": 0.89,
                "Script Clarity": 0.91,
                "Audio Quality": 0.90,
                "Brand Safety": 0.88,
                "Conversion Potential": 0.82,
            },
            "issues": [
                {
                    "severity": "major",
                    "category": "Compliance",
                    "desc": "Direct comparison to AirPods Pro 2 ('差距只有6dB') may trigger competitor comparison rules on Douyin. Reframe as standalone specs.",
                    "fix": "Remove brand comparison. State: '42dB hybrid ANC, among the top in its price segment'.",
                    "ts": "03:00 - 03:30",
                },
                {
                    "severity": "minor",
                    "category": "Visual-Script Sync",
                    "desc": "Opening hook claims the host is wearing the earbuds with construction noise in the background — the visual frame should show the host in that environment.",
                    "fix": "Ensure the opening frame shows the host wearing the earbuds with visible (but silent) construction in the background.",
                    "ts": "00:00 - 00:30",
                },
            ],
            "approved": False,
            "revision_note": "Compliance issue with competitor comparison is critical for platform acceptance. Revise Segment 2 and re-submit.",
        },
        "tokens": {"scout": 2140, "script": 7520, "qa": 6680, "revision": 4920},
    },
}

MODEL_OPTIONS = {
    "Claude Sonnet 4 (Vision)": {"provider": "Anthropic", "vision": True, "ctx": "200K"},
    "GPT-4o (Vision)": {"provider": "OpenAI", "vision": True, "ctx": "128K"},
    "Gemini 2.5 Pro (Vision)": {"provider": "Google", "vision": True, "ctx": "1M"},
    "Claude Opus 4 (Vision)": {"provider": "Anthropic", "vision": True, "ctx": "200K"},
    "GPT-4o-mini (Text only)": {"provider": "OpenAI", "vision": False, "ctx": "128K"},
}


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════

with st.sidebar:
    st.markdown("### ⚙️ Pipeline Configuration")

    st.markdown("**Model Selection**")
    st.caption("Select models for each agent (multi-model for high throughput)")
    selected_models = []
    for model_name, info in MODEL_OPTIONS.items():
        label = f"{model_name} — {info['ctx']} ctx"
        if st.checkbox(label, value=model_name in ["Claude Sonnet 4 (Vision)", "GPT-4o (Vision)"], key=f"mdl_{model_name}"):
            selected_models.append(model_name)

    st.divider()

    st.markdown("**Product Selection**")
    product_name = st.selectbox(
        "Choose a product to process",
        options=list(PRODUCTS.keys()),
        index=0,
    )

    st.divider()

    st.markdown("**Pipeline Settings**")
    platform = st.selectbox("Target Platform", ["Douyin", "Kuaishou", "Taobao Live", "TikTok"], index=0)
    target_min = st.slider("Target Script Duration (min)", 5, 30, 15)
    max_revisions = st.slider("Max QA Revisions", 1, 5, 3)

    st.divider()
    st.markdown(
        "<div style='text-align:center;color:#666;font-size:0.72rem;'>"
        "A-GELiP v1.0<br>Multi-Modal Agentic Pipeline"
        "</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════

st.markdown("""
<div class="agelip-header">
    <h1>📺 A-GELiP: Autonomous E-commerce Livestreaming &amp; Asset Pipeline</h1>
    <p>A visualization dashboard for multi-modal, agentic product content generation &mdash; Vision &times; Text &times; Audio at scale.</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════

if "generated" not in st.session_state:
    st.session_state.generated = False
    st.session_state.product_data = None
    st.session_state.iteration = 0
    st.session_state.gen_time = 0.0


# ══════════════════════════════════════════════
# GENERATE BUTTON
# ══════════════════════════════════════════════

col_btn_l, col_btn_c, col_btn_r = st.columns([1, 2, 1])
with col_btn_c:
    generate_clicked = st.button("🚀  Generate Livestream Pipeline", use_container_width=True, type="primary")

if generate_clicked:
    with st.spinner("Running multi-modal pipeline... Scout (Vision) → Script (LLM) → QA (Review)"):
        time.sleep(1.2)  # simulate pipeline latency
    st.session_state.generated = True
    st.session_state.product_data = PRODUCTS[product_name]
    st.session_state.iteration += 1
    st.session_state.gen_time = 2.4 + (0.3 * len(selected_models))


# ══════════════════════════════════════════════
# METRIC CARDS
# ══════════════════════════════════════════════

data = st.session_state.product_data
if data:
    total_tok = sum(data["tokens"].values())
    qa_score = data["qa_review"]["overall_score"]
    iter_val = st.session_state.iteration
    delta_tok = f"+{total_tok:,}"
else:
    iter_val = 0
    total_tok = 0
    qa_score = 0.0
    delta_tok = "—"

st.markdown(f"""
<div class="metric-row">
    <div class="metric-card">
        <div class="label">Current Iteration</div>
        <div class="value">{iter_val}</div>
        <div class="delta {'up' if iter_val > 0 else ''}">{'pipeline cycle' if iter_val > 0 else 'awaiting input'}</div>
    </div>
    <div class="metric-card">
        <div class="label">Total Token Consumption (Est.)</div>
        <div class="value">{total_tok:,}</div>
        <div class="delta up">{delta_tok} this run</div>
    </div>
    <div class="metric-card">
        <div class="label">Image Quality Score (Avg.)</div>
        <div class="value">{data['scout_analysis']['quality_score'] if data else '—'}</div>
        <div class="delta up">{'across ' + str(len(data['features'])) + ' features' if data else '—'}</div>
    </div>
    <div class="metric-card">
        <div class="label">Models Online</div>
        <div class="value">{len(selected_models)}</div>
        <div class="delta">{'vision enabled' if any(MODEL_OPTIONS[m]['vision'] for m in selected_models) else 'text only'}</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# THREE-COLUMN AGENT PANELS
# ══════════════════════════════════════════════

if not data:
    st.info("Select a product in the sidebar and click **Generate** to start the pipeline.")
    st.stop()

scout_data = data["scout_analysis"]
script_segs = data["script_segments"]
qa = data["qa_review"]

col1, col2, col3 = st.columns(3)

# ── Column 1: Scout Agent (Vision) ──
with col1:
    st.markdown("""
    <div class="agent-panel">
        <h3>🔍 Scout Agent <span class="agent-badge badge-vision">VISION</span></h3>
    """, unsafe_allow_html=True)

    st.image(data["image_url"], caption=f"Product: {product_name}", use_container_width=True)

    st.markdown(f"**Category:** `{scout_data['product_category']}`")
    st.markdown(f"**Visual Style:** `{scout_data['visual_style']}`")
    st.markdown(f"**Target:** {scout_data['target_demographic']}")

    st.markdown("**Key Visual Features:**")
    chips = "".join(f'<span class="feature-chip">{f}</span>' for f in data["features"])
    st.markdown(chips, unsafe_allow_html=True)

    st.markdown(f"""
    **Color Palette:**
    <div style="display:flex;gap:6px;margin:0.4rem 0;">
        {''.join(f'<div style="width:32px;height:32px;border-radius:6px;background:{c};border:1px solid #444;" title="{c}"></div>' for c in scout_data['color_palette'])}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-top:0.8rem;font-size:0.75rem;color:#888;">
        Confidence: <b>{scout_data['confidence']:.0%}</b> &nbsp;|&nbsp;
        Quality: <b>{scout_data['quality_score']:.0%}</b> &nbsp;|&nbsp;
        Tokens: <b>{data['tokens']['scout']:,}</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Column 2: Script Agent (Text) ──
with col2:
    st.markdown("""
    <div class="agent-panel">
        <h3>📝 Script Agent <span class="agent-badge badge-text">LONG-CTX</span></h3>
    """, unsafe_allow_html=True)

    total_dur = sum(int(s["duration"].replace("s", "")) for s in script_segs)
    st.markdown(f"**{len(script_segs)} Segments** &nbsp;|&nbsp; **{total_dur // 60}m {total_dur % 60}s** &nbsp;|&nbsp; **{data['tokens']['script']:,} tokens**")
    st.markdown(f"<div style='height:4px;'></div>", unsafe_allow_html=True)

    for seg in script_segs:
        st.markdown(f"""
        <div class="script-seg">
            <div class="seg-title">{seg['icon']} Segment — {seg['name']} [{seg['duration']}]</div>
            <div class="seg-body">{seg['narration'].replace(chr(10), '<br>')}</div>
            <div style="margin-top:0.4rem;font-size:0.7rem;color:#888;">
                🖥️ {seg['on_screen']}<br>
                💬 {seg['interaction']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Column 3: QA Agent (Multimodal Review) ──
with col3:
    st.markdown("""
    <div class="agent-panel">
        <h3>🛡️ QA Agent <span class="agent-badge badge-multi">MULTIMODAL</span></h3>
    """, unsafe_allow_html=True)

    # Overall score
    score_color = "#4ade80" if qa["overall_score"] >= 0.85 else "#fbbf24" if qa["overall_score"] >= 0.75 else "#ef4444"
    st.markdown(f"""
    <div style="text-align:center;margin:0.5rem 0;">
        <div style="font-size:0.72rem;color:#888;text-transform:uppercase;letter-spacing:0.08em;">Overall Score</div>
        <div style="font-size:2.2rem;font-weight:800;color:{score_color};">{qa['overall_score']:.1%}</div>
        <div style="font-size:0.78rem;color:{'#4ade80' if qa['approved'] else '#ef4444'};">
            {'✅ APPROVED' if qa['approved'] else '❌ REVISION NEEDED'}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Dimension bars
    st.markdown("**Dimension Scores:**")
    for dim, score in qa["dimensions"].items():
        bar_color = "#4ade80" if score >= 0.85 else "#fbbf24" if score >= 0.75 else "#ef4444"
        st.markdown(f"""
        <div style="font-size:0.75rem;color:#b0b0d0;margin-bottom:0.15rem;">
            {dim}: <b>{score:.0%}</b>
        </div>
        <div class="qa-bar-container">
            <div class="qa-bar-fill" style="width:{score*100}%;background:{bar_color};"></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"<div style='height:6px;'></div>", unsafe_allow_html=True)

    # Issues
    st.markdown(f"**Issues Found ({len(qa['issues'])}):**")
    for issue in qa["issues"]:
        sev_class = issue["severity"]
        sev_icon = {"critical": "🔴", "major": "🟡", "minor": "🔵"}[sev_class]
        st.markdown(f"""
        <div class="qa-issue {sev_class}">
            {sev_icon} <b>[{issue['severity'].upper()}]</b> {issue['category']}<br>
            <span style="font-size:0.72rem;">{issue['desc']}</span><br>
            <span style="font-size:0.72rem;color:#4ade80;">💡 Fix: {issue['fix']}</span><br>
            <span style="font-size:0.68rem;color:#666;">⏱️ {issue['ts']}</span>
        </div>
        """, unsafe_allow_html=True)

    # Revision note
    st.markdown(f"""
    <div style="margin-top:0.8rem;padding:0.6rem;background:#1a1a2e;border-radius:6px;font-size:0.75rem;color:#b0b0d0;">
        <b>Revision Note:</b> {qa['revision_note']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-top:0.6rem;font-size:0.72rem;color:#888;">
        Tokens: <b>{data['tokens']['qa']:,}</b> &nbsp;|&nbsp;
        {'Revision tokens: <b>' + f"{data['tokens']['revision']:,}" + '</b>' if data['tokens']['revision'] > 0 else 'No revision needed'}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# FOOTER: TOKEN BREAKDOWN
# ══════════════════════════════════════════════

st.divider()
t = data["tokens"]
total = sum(t.values())
cost_est = total * 0.000005

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Scout Tokens", f"{t['scout']:,}")
c2.metric("Script Tokens", f"{t['script']:,}")
c3.metric("QA Tokens", f"{t['qa']:,}")
c4.metric("Revision Tokens", f"{t['revision']:,}")
c5.metric("Total / Product", f"{total:,}")

st.caption(
    f"Estimated cost per product: **${cost_est:.4f}** &nbsp;|&nbsp; "
    f"Projected daily cost (10K products): **${cost_est * 10000:.2f}** &nbsp;|&nbsp; "
    f"Projected daily tokens: **{total * 10000:,}**"
)
