"""业务支持的作物目录；前端也读取同一 JSON，不在各路由重复枚举。

目录只说明可选择的作物和补充信息，不代表模型已经可用。
识别是否开放仍由 ModelRegistry 校验实际模型包决定。
"""
import json
import re
from pathlib import Path
from typing import Literal

CROP_CATALOG = json.loads(
    (Path(__file__).resolve().parents[3] / "knowledge/crops.json").read_text(encoding="utf-8")
)
# Pydantic 会把动态 Literal 展开成 OpenAPI enum，拒绝未支持的病害作物。
Crop = Literal[tuple(CROP_CATALOG)]
CROP_NAMES = {crop: item["name"] for crop, item in CROP_CATALOG.items()}
CROP_ALIASES = {crop: tuple(item["aliases"]) for crop, item in CROP_CATALOG.items()}
STAGES = {crop: item["stages"] for crop, item in CROP_CATALOG.items()}
DEMO_CARDS = {crop: item["demo_card"] for crop, item in CROP_CATALOG.items()}


# Ambiguous colloquial names retain both possibilities until the user confirms.
CROP_AMBIGUITIES = json.loads(
    (Path(__file__).resolve().parents[3] / "knowledge/crop-ambiguities.json").read_text(encoding="utf-8")
)
_CROP_TERMS = {term: frozenset({crop}) for crop, item in CROP_CATALOG.items()
               for term in [item["name"], *item["aliases"]]}
_CROP_TERMS.update({term: frozenset(crops) for term, crops in CROP_AMBIGUITIES.items()})
_CROP_PATTERN = re.compile("|".join(re.escape(term) for term in sorted(_CROP_TERMS, key=len, reverse=True)))


def named_crops(text):
    """Longest non-overlapping mentions keep 胡萝卜 from matching 萝卜 too."""
    compact = re.sub(r"\s+", "", text)
    return frozenset(crop for match in _CROP_PATTERN.finditer(compact)
                     for crop in _CROP_TERMS[match.group()])
