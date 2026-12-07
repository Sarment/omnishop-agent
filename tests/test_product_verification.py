import pytest

from omnishop.agent.tools import verify_product_requirements


def product(title, features=(), price=12):
    return {"parent_asin": "B000000001", "title": title, "features": list(features), "description": [],
            "attributes": [], "price": price, "currency": "USD", "category_path": []}


@pytest.mark.parametrize(("item", "requirements", "expected"), [
    (product("Tablet case", ["Compatible with iPad Air 2.", "Shoulder strap."]),
     {"compatible_with": "iPad Air 2", "required_phrases": ["shoulder strap"]}, "supported"),
    (product("Phone case", ["Compatible with iPhone 13 Pro Max."]),
     {"compatible_with": "iPhone 13 Pro"}, "unverified"),
    (product("Phone case", ["Not compatible with iPhone 13 Pro."]),
     {"compatible_with": "iPhone 13 Pro"}, "unverified"),
    (product("Tablet cover", ["This case is compatible with Samsung Galaxy Tab A7 Lite 8.7 inch Model.",
                              "The Galaxy Tab A7 Lite 2021 tablet itself doesn't have sleep/wake capabilities."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "supported"),
    (product("Tablet cover", ["This case is compatible with Samsung Galaxy Tab A7 Lite 8.7 inch Model.",
                              "Select the Galaxy Tab A7 Lite variant before purchase."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "unverified"),
    (product("Tablet cover", ["Compatible with Samsung Galaxy Tab A7 Lite 8.7 inch Model.",
                              "Does not fit Samsung Galaxy Tab A7 Lite."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "unverified"),
    (product("Tablet cover", ["Compatible with Samsung Galaxy Tab A7 Lite Model Plus."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "unverified"),
    (product("Tablet cover", ["Designed for Galaxy Tab A7 Lite 8.7 inch 2021, not fit other tablet."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "supported"),
    (product("Tablet cover", ["Compatible with Galaxy Tab A7 Lite 8.7” (2021)."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "supported"),
    (product("Tablet cover", ["Compatible with Galaxy Tab A7 Lite, not fit Galaxy Tab A7 Lite."]),
     {"compatible_with": "Galaxy Tab A7 Lite"}, "unverified"),
    (product("Fountain pen", ["Blue ink cartridges available separately."]),
     {"required_phrases": ["blue ink cartridges"]}, "unverified"),
    (product("Fountain pen", ["Includes blue ink cartridges.", "Blue ink cartridges are optional."]),
     {"required_phrases": ["blue ink cartridges"]}, "unverified"),
    (product("Ink cartridge", price=None), {"budget_minor": 2000}, "unverified"),
    (product("Ink cartridge", price=20), {"budget_minor": 2000}, "mismatch"),
    (product("Ink cartridge", price=20), {"budget_minor": 2000, "budget_inclusive": True}, "supported"),
])
def test_checks_preserve_missing_evidence_variants_and_budget(item, requirements, expected):
    result = verify_product_requirements(item, **requirements)
    assert result["verification"]["status"] == expected
    for check in result["verification"]["checks"]:
        assert all(ref.startswith("silver:B000000001:") for ref in check["evidence_refs"])


def test_combined_check_does_not_hide_unknown_feature():
    result = verify_product_requirements(product("Pen", price=9), budget_minor=1000,
                                         required_phrases=["extra fine"])
    assert [check["status"] for check in result["verification"]["checks"]] == ["supported", "unverified"]
    assert result["verification"]["status"] == "unverified"
