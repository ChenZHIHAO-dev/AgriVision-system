from pathlib import Path

import pytest

from app.knowledge import Knowledge

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def knowledge():
    return Knowledge(ROOT)


def test_black_spot_symptom_id_does_not_become_pathogen_diagnosis(knowledge):
    symptom = knowledge.get("radish_black_leaf_spot")
    alternaria = knowledge.get("radish_alternaria_leaf_spot")
    assert symptom["kind"] == "symptom" and "症状参考" in symptom["title"]
    assert alternaria["kind"] == "disease" and "链格孢性" in alternaria["title"]
    assert any("不自动" in limit for limit in symptom["evidence_limits"])
    case = {"crop": "radish", "disease_id": "radish_black_leaf_spot", "evidence": {}}
    assert knowledge.recognition_cards(case) == [symptom]
    assert alternaria not in knowledge.recognition_cards(case)


@pytest.mark.parametrize(("query", "expected"), [
    ("白萝卜根肿病怎么拍", "radish_clubroot"),
    ("白萝卜软腐病症状", "radish_bacterial_soft_rot"),
    ("萝卜黑腐病", "radish_black_rot"),
    ("萝卜黑根病", "radish_black_root"),
    ("萝卜尾孢叶斑病", "radish_cercospora_leaf_spot"),
    ("萝卜白锈病", "radish_white_rust"),
    ("萝卜小菜蛾", "radish_diamondback_moth"),
])
def test_radish_and_white_radish_retrieve_their_own_organ_reference(knowledge, query, expected):
    cards = knowledge.search(query, "carrot")
    assert cards and cards[0]["id"] == expected
    assert all(card["crop"] in {"radish", "general"} for card in cards)


def test_carrot_is_not_radish_even_when_context_was_radish(knowledge):
    assert all(card["crop"] in {"carrot", "general"}
               for card in knowledge.search("胡萝卜叶枯病", "radish"))


def test_organ_kind_and_claim_evidence_are_complete(knowledge):
    cards = [card for card in knowledge.cards if card["crop"] == "radish"]
    assert len({card["id"] for card in cards}) == len(cards)
    assert {card["kind"] for card in cards} == {"disease", "symptom", "pest"}
    assert {card["organ"] for card in cards} >= {"leaf", "root"}
    for card in cards:
        assert card["organ"] in {"leaf", "root", "stem", "whole"}
        assert set(card.get("related_organs", [])) <= {"leaf", "root", "stem", "whole"}
        assert card["differential_diagnosis"] and card["photo_tips"]
        assert card["actions"] and card["evidence_limits"]
        urls = {source["url"] for source in card["sources"]}
        for source in card["sources"]:
            assert source["url"].startswith("https://")
            assert source["publisher"] and source["region"] and source["accessed_at"]
            assert source["date"] or source.get("date_note")
        for evidence in card["management_evidence"]:
            assert set(evidence["source_urls"]) <= urls
            assert all(0 <= i < len(card["actions"]) for i in evidence["action_indexes"])


def test_virus_like_symptoms_and_insect_damage_are_distinct(knowledge):
    mosaic = knowledge.get("radish_mosaic")
    assert mosaic["kind"] == "symptom" and "症状参考" in mosaic["title"]
    for name in ("radish_flea_beetle", "radish_aphids", "radish_imported_cabbageworm", "radish_diamondback_moth"):
        card = knowledge.get(name)
        assert card["kind"] == "pest" and "虫害" in card["category"]
        assert knowledge.advice("radish", name)["products"] == []
    assert knowledge.get("radish_black_rot")["organ"] == "root"
    assert "leaf" in knowledge.get("radish_black_rot")["related_organs"]
