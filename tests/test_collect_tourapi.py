from src import collect_tourapi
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


def test_location_based_places_reads_all_pages(monkeypatch):
    requested_pages = []

    def fake_request(_operation, params):
        page = params["pageNo"]
        requested_pages.append(page)
        items = [
            {
                "contentid": f"{page}-{index}",
                "title": f"장소 {page}-{index}",
                "contenttypeid": "39",
                "mapx": "129.0",
                "mapy": "35.0",
                "dist": "100",
            }
            for index in range(2 if page == 1 else 1)
        ]
        return {
            "response": {
                "body": {
                    "totalCount": 3,
                    "items": {"item": items},
                }
            }
        }

    monkeypatch.setattr(collect_tourapi, "request_tourapi", fake_request)

    result = collect_tourapi.get_location_based_places(
        129.0,
        35.0,
        num_of_rows=2,
    )

    assert requested_pages == [1, 2]
    assert result["content_id"].tolist() == ["1-0", "1-1", "2-0"]
