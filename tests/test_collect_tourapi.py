from src.collect_tourapi import _extract_items


def test_extract_items_accepts_empty_string_from_tourapi():
    data = {
        "response": {
            "body": {
                "items": "",
            }
        }
    }

    assert _extract_items(data) == []
