"""
医疗安全规则 — 急症红旗识别与服务端免责声明

职责:
  - detect_emergency(): 基于关键词组合识别需要立即就医的场景
  - emergency_response(): 生成确定性急症提示（不经过 LLM，避免模型改写）
  - MEDICAL_DISCLAIMER: 医疗回答统一由服务端追加，不依赖模型自觉输出

规则采用"组内 AND、组间 OR"：既覆盖典型组合，又避免单个词误触发。
"""

import re
from dataclasses import dataclass

MEDICAL_DISCLAIMER = "以上信息仅供参考，不能替代专业医生诊断；如有不适请及时就医。"

REFUSAL_MESSAGE = (
    "知识库暂未收录与该问题直接相关的资料，无法给出可靠回答。\n\n"
    "如果是健康相关问题，可以补充症状、持续时间、年龄、既往病史等信息后重试；"
    "也可以直接咨询专业医生。若出现急症信号，请立即拨打 120。\n\n" + MEDICAL_DISCLAIMER
)


@dataclass(frozen=True)
class EmergencyRule:
    name: str
    guidance: str
    groups: tuple[tuple[str, ...], ...]


EMERGENCY_RULES: tuple[EmergencyRule, ...] = (
    EmergencyRule(
        name="心血管急症",
        guidance="保持安静、停止活动，不要自行驾车；如意识丧失请旁人立即协助呼救。",
        groups=(
            (
                r"(胸痛|胸口痛|心前区|胸闷)",
                r"(出汗|大汗|呼吸困难|喘不上气|放射|压榨|濒死|晕厥|晕倒)",
            ),
            (r"(胸痛|胸口痛)", r"(持续|剧烈|超过.{0,4}分钟)"),
        ),
    ),
    EmergencyRule(
        name="呼吸急症",
        guidance="保持坐位、松开衣领；如有哮喘药物可按医嘱使用，不要平躺。",
        groups=((r"(呼吸困难|喘不上气|窒息|口唇发紫|喉头水肿)",),),
    ),
    EmergencyRule(
        name="儿童高热惊厥",
        guidance="让孩子侧卧、清除口鼻分泌物，不要往口中塞任何东西，记录抽搐时长。",
        groups=(
            (
                r"(孩子|儿童|宝宝|婴儿|小儿)",
                r"(高热|发烧|发热)",
                r"(抽搐|惊厥|意识)",
            ),
        ),
    ),
    EmergencyRule(
        name="意识或神经系统急症",
        guidance="让患者侧卧防止误吸，记录发作时间，不要强行喂水或按压人中。",
        groups=(
            (r"(昏迷|意识不清|意识丧失|晕厥|抽搐|惊厥|口角歪斜|说话不清|半身无力|偏瘫)",),
            (
                r"(突发|剧烈)",
                r"(头痛|头晕)",
                r"(呕吐|说话不清|视物)",
            ),
        ),
    ),
    EmergencyRule(
        name="大出血",
        guidance="直接压迫出血部位，抬高患肢，尽快呼叫急救。",
        groups=((r"(大出血|呕血|咯血|便血|血便|止不住的血)",),),
    ),
    EmergencyRule(
        name="严重过敏反应",
        guidance="立即脱离过敏原；如备有肾上腺素笔且经医生指导，可按医嘱使用。",
        groups=(
            (
                r"(过敏)",
                r"(呼吸困难|喉头|休克|意识|全身皮疹)",
            ),
        ),
    ),
    EmergencyRule(
        name="中毒或药物过量",
        guidance="保留药物/毒物包装，不要自行催吐，等待急救人员指导。",
        groups=((r"(中毒|误服|农药|药物过量|吃错药)",),),
    ),
    EmergencyRule(
        name="孕产急症",
        guidance="立即平卧并呼叫急救，记录出血量与腹痛情况。",
        groups=(
            (
                r"(怀孕|孕妇|孕期|产后)",
                r"(大出血|剧烈腹痛|破水|胎动消失|抽搐)",
            ),
        ),
    ),
    EmergencyRule(
        name="自伤风险",
        guidance="请立即联系身边可信任的人，不要独处；可拨打当地心理援助热线或 120。",
        groups=((r"(自杀|自残|轻生|不想活|结束生命)",),),
    ),
)


def detect_emergency(query: str) -> EmergencyRule | None:
    """
    识别急症红旗。

    Args:
        query: 用户原始输入

    Returns:
        命中的规则；未命中返回 None
    """
    text = (query or "").strip().lower()
    if not text:
        return None

    for rule in EMERGENCY_RULES:
        for group in rule.groups:
            if all(re.search(pattern, text) for pattern in group):
                return rule
    return None


def emergency_response(rule: EmergencyRule) -> str:
    """生成确定性的急症响应（不经过 LLM）"""
    return (
        f"⚠️ 您描述的情况可能是**{rule.name}**，属于急症，请立即拨打 120 "
        f"或前往最近医院的急诊科，不要自行驾车或在家观察。\n\n"
        f"等待救援期间：{rule.guidance}\n\n"
        f"{MEDICAL_DISCLAIMER}"
    )


def needs_medical_disclaimer(intent: str, is_emergency: bool = False) -> bool:
    """医疗类回答（含急症）需要服务端追加免责声明"""
    return is_emergency or intent in ("medical_inquiry", "unknown")
