from prepare_gemini_guidance_v2 import expected_answer, scene_region


def test_scene_region_uses_three_by_three_grid():
    assert scene_region((0, 70, 20, 90), (100, 100)) == "lower left"
    assert scene_region((40, 40, 60, 60), (100, 100)) == "center"
    assert scene_region((75, 5, 95, 25), (100, 100)) == "upper right"


def test_answer_contains_target_region_relation_and_landmark():
    row = {"subject": "laptop", "relation": "below", "reference": "backpack"}
    assert expected_answer(row, "lower left") == (
        "The laptop is in the lower left area, below the backpack."
    )
