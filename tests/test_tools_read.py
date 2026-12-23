import re

import pytest

from agent.tools import PART_SIZE, TOOL_SCHEMAS, BrowserTools
from twkit import Sites

URLS = Sites().urls
WIKI = URLS["wiki"]
SHOP = URLS["shop"].removesuffix("/abc")


def asins(text):
    return list(dict.fromkeys(re.findall(r"/item_page/[^/]+/([^/]+)/", text)))


def test_open_page_numbers_links(tools):
    text = tools.open_page(WIKI + "/wiki/Physics")
    assert "Part 1 of" in text and re.search(r"matter \[\d+\]", text)


def test_part_out_of_range(tools):
    text = tools.run("open_page", {"url": WIKI + "/wiki/Physics", "part": 99})
    assert text.startswith("ERROR:")


def test_second_part_differs_from_first(tools):
    first = tools.open_page(WIKI + "/wiki/Physics")
    second = tools.open_page(WIKI + "/wiki/Physics", part=2)
    assert "Part 2 of" in second
    assert first.split("\n\n", 1)[1] != second.split("\n\n", 1)[1]
    assert len(second) < PART_SIZE + 300


def test_click_follows_numbered_link(tools):
    number = re.search(r"matter \[(\d+)\]", tools.open_page(WIKI + "/wiki/Physics")).group(1)
    assert "/wiki/matter" in tools.click(int(number)).lower()


def test_click_unknown_number(tools):
    tools.open_page(WIKI + "/wiki/Physics")
    assert tools.run("click", {"number": 99999}).startswith("ERROR:")


def test_page_exists(tools):
    assert tools.page_exists(WIKI + "/wiki/Physics").startswith("EXISTS")
    assert tools.page_exists(WIKI + "/wiki/Zzqqx").startswith("NOT FOUND")


def test_page_exists_keeps_the_open_page(tools):
    tools.open_page(WIKI + "/wiki/Physics")
    tools.page_exists(WIKI + "/wiki/Italy")
    assert tools.page.url.endswith("/wiki/Physics")


@pytest.mark.parametrize("name", ["open_page", "page_exists"])
def test_external_url_is_blocked(tools, name):
    assert tools.run(name, {"url": "https://example.com"}).startswith("ERROR:")


def test_shop_url_uses_own_session(tools):
    text = tools.open_page(SHOP + "/abc")
    assert "/test-read" in tools.page.url
    assert "/abc" not in text


def test_shop_page_exists_before_any_visit(tools):
    url = SHOP + "/search_results/abc/%5B%27sardine%27%5D/1"
    assert tools.page_exists(url).startswith("EXISTS")


def test_session_name_with_fixed_is_refused(page):
    with pytest.raises(ValueError):
        BrowserTools(page, "fixed-1")


def test_news_search_positions_continue(tools):
    text = tools.search("news", "Iran", page=2)
    assert "\n11. " in text and "\n20. " in text and "663" in text
    assert re.search(r"\d{4}-\d{2}-\d{2}", text)


def test_news_search_past_last_page(tools):
    text = tools.search("news", "Iran", page=999)
    assert text.startswith("ERROR:") and "67" in text


def test_news_search_last_page_positions(tools):
    text = tools.search("news", "Iran", page=67)
    assert "\n663. " in text and "\n664. " not in text


def test_search_without_results(tools):
    for site in ["wiki", "news", "shop"]:
        assert "0 results" in tools.search(site, "zzqqxx")


def test_wiki_search_exact_title_first(tools):
    assert re.search(r"1\. Italy .*exact title", tools.search("wiki", "Italy"))


def test_shop_search_price_and_cap(tools):
    assert "$100.0" in tools.search("shop", "sardine")
    assert "WARNING" in tools.search("shop", "shirt")


def test_shop_search_matches_site_form(tools, browser):
    form_page = browser.new_page()
    form_page.goto(SHOP + "/test-form")
    form_page.locator("input[name=search_query]:visible").first.fill("Red Shirt")
    form_page.locator("input[name=search_query]:visible").first.press("Enter")
    form_page.wait_for_url("**/search_results/**")
    hrefs = form_page.eval_on_selector_all(
        'a[href*="/item_page/"]', "links => links.map(link => link.href)"
    )
    form_page.context.close()

    expected = asins("\n".join(hrefs))
    assert expected and asins(tools.search("shop", "Red Shirt")) == expected


@pytest.mark.parametrize("query", ["queen's", "salt & sugar", "c#", "his/hers"])
@pytest.mark.parametrize("site", ["wiki", "news", "shop"])
def test_special_characters(tools, site, query):
    assert not tools.run("search", {"site": site, "query": query}).startswith("ERROR:")


def test_find_whole_word_vs_inside(local_page_tools):
    assert "whole word: 1" in local_page_tools.find_in_page("ship")
    assert "inside other words: 1" in local_page_tools.find_in_page("ship")


def test_find_beyond_first_part(tools):
    filler = "<p>nothing to see here.</p>" * 600
    tools.page.set_content(filler + "<p>A zebra hides at the end.</p>")
    text = tools.find_in_page("zebra")
    assert "whole word: 1" in text and "A zebra hides at the end." in text


def test_find_shows_at_most_ten_sentences(tools):
    tools.page.set_content("<p>One cat here.</p>" * 30)
    text = tools.find_in_page("cat")
    assert "whole word: 30" in text and text.count("\n- ") == 10


def test_popup_is_folded_into_main_page(tools):
    tools.page.set_content(f'<a href="{WIKI}/wiki/Physics" target="_blank">go</a>')
    tools.find_in_page("go")
    text = tools.click(1)
    assert tools.page.url == WIKI + "/wiki/Physics"
    assert "Part 1 of" in text
    assert len(tools.page.context.pages) == 1


def test_external_popup_is_blocked(tools):
    tools.page.set_content('<a href="https://example.com" target="_blank">go</a>')
    tools.find_in_page("go")
    assert tools.run("click", {"number": 1}).startswith("ERROR:")
    assert len(tools.page.context.pages) == 1


def test_unknown_tool(tools):
    assert tools.run("fly", {}).startswith("ERROR:")


def test_wrong_arguments(tools):
    assert tools.run("open_page", {"address": WIKI}).startswith("ERROR:")


def test_schemas_match_methods(tools):
    for schema in TOOL_SCHEMAS:
        assert schema["description"] and schema["input_schema"]["type"] == "object"
        assert callable(getattr(tools, schema["name"]))
    assert len(TOOL_SCHEMAS) == 5


def test_result_without_date_or_price(tools):
    tools.page.set_content('<a href="/news/Only one">Only one</a>')
    results = tools._read_results('a[href^="/news/"]', r"\d{4}-\d{2}-\d{2}")
    assert [result["title"] for result in results] == ["Only one"]
