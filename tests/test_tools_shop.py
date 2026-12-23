import ast
import re
import time
from urllib.parse import unquote

import pytest

import agent.tools
from agent.tools import TOOL_SCHEMAS, BrowserTools
from twkit import Sites

URLS = Sites().urls
NEWS = URLS["news"]
WIKI = URLS["wiki"]
SHOP = URLS["shop"].removesuffix("/abc")

SARDINES = SHOP + "/item_page/abc/B07BBQDRDR/%5B'sardine'%5D/1/%7B%7D"
SHIRT = SHOP + "/item_page/abc/B09QQP3356/%5B'shirt'%5D/1/%7B%7D"
SHIRT_IN_GRAY = SHIRT.replace("%7B%7D", "%7B'color':%20'gray'%7D")
QUOTED_SIZES = SHOP + "/item_page/abc/B08YH6Y6FQ/%5B'curtain'%5D/1/%7B%7D"


def code(text):
    return re.search(r"Confirmation code: ([A-Z0-9]{10})", text).group(1)


def watch_requests(tools):
    urls = []
    tools.page.on("request", lambda request: urls.append(request.url))
    return urls


def orders_in(urls):
    return [url for url in urls if "/done/" in url]


def ordered_options(urls):
    order_url = orders_in(urls)[-1]
    return ast.literal_eval(unquote(order_url.split("/done/")[1].split("/", 2)[2]))


def serve_page(tools, url_pattern, html):
    tools.page.route(
        url_pattern, lambda route: route.fulfill(content_type="text/html", body=html)
    )


def fake_product(option_url):
    return (
        f'<input type="radio" name="color" value="a/b" data-url="{option_url}" '
        'onclick="location.href = this.dataset.url">'
        '<form action="/done/test-read/B07BBQDRDR/%7B%7D" method="post">'
        "<button>Buy</button></form>"
    )


def test_order_without_options_needed(tools):
    assert re.search(r"Confirmation code: [A-Z0-9]{10}", tools.place_order(SARDINES))


def test_missing_options_are_listed(tools):
    urls = watch_requests(tools)
    text = tools.place_order(SHIRT, {"color": "black"})
    assert text.startswith("NOT ORDERED:") and "size" in text and "xx-large" in text
    assert orders_in(urls) == []


def test_unknown_value_is_refused(tools):
    urls = watch_requests(tools)
    text = tools.place_order(SHIRT, {"color": "pink", "size": "small"})
    assert text.startswith("NOT ORDERED:") and "light blue" in text
    assert orders_in(urls) == []


def test_unknown_option_name_is_refused(tools):
    urls = watch_requests(tools)
    text = tools.place_order(SHIRT, {"color": "black", "size": "small", "fit": "slim"})
    assert text.startswith("NOT ORDERED:") and "fit" in text and "xx-large" in text
    assert orders_in(urls) == []


def test_options_on_a_product_without_options(tools):
    urls = watch_requests(tools)
    text = tools.place_order(SARDINES, {"color": "black"})
    assert text.startswith("NOT ORDERED:") and "no options" in text
    assert orders_in(urls) == []


def test_options_change_the_code(tools):
    small = code(tools.place_order(SHIRT, {"color": "black", "size": "small"}))
    large = code(tools.place_order(SHIRT, {"color": "Black", "size": "large"}))
    none = code(tools.place_order(SHIRT, leave_others_unset=True))
    assert len({small, large, none}) == 3


def test_answer_names_product_and_options(tools):
    text = tools.place_order(SHIRT, {"color": "Light Blue", "size": "small"})
    assert "B09QQP3356" in text and "color=light blue, size=small" in text


def test_options_already_in_the_url_are_dropped(tools):
    urls = watch_requests(tools)
    clean = code(tools.place_order(SHIRT, leave_others_unset=True))
    assert code(tools.place_order(SHIRT_IN_GRAY, leave_others_unset=True)) == clean

    text = tools.place_order(SHIRT_IN_GRAY, {"size": "small"})
    assert text.startswith("NOT ORDERED:")
    assert len(orders_in(urls)) == 2 and "gray" not in "".join(orders_in(urls))


@pytest.mark.parametrize(
    "url",
    [
        WIKI + "/wiki/Physics",
        SHOP + "/abc",
        SHOP + "/search_results/abc/%5B'sardine'%5D/1",
        SHOP + "/item_page/abc/B000000000/%5B'sardine'%5D/1/%7B%7D",
    ],
    ids=["wiki", "shop home", "search results", "unknown product"],
)
def test_page_that_is_not_a_product(tools, url):
    urls = watch_requests(tools)
    assert tools.place_order(url).startswith("ERROR:")
    assert orders_in(urls) == []


def test_option_value_that_breaks_the_route(tools):
    urls = watch_requests(tools)
    broken_url = "/item_page/test-read/B07BBQDRDR/x/1/%7B'color':%20'a/b'%7D"
    serve_page(tools, "**/B07BBQDRDR/**/%7B%7D", fake_product(broken_url))
    assert tools.place_order(SARDINES, {"color": "a/b"}).startswith("ERROR:")
    assert orders_in(urls) == []


def test_buy_form_without_the_chosen_option(tools):
    urls = watch_requests(tools)
    same_page = "/item_page/test-read/B07BBQDRDR/x/1/other"
    serve_page(tools, "**/item_page/**", fake_product(same_page))
    assert tools.place_order(SARDINES, {"color": "a/b"}).startswith("ERROR:")
    assert orders_in(urls) == []


def test_confirmation_page_without_code(tools):
    serve_page(tools, "**/done/**", "<p>Thank you</p>")
    assert tools.place_order(SARDINES).startswith("ERROR:")


def test_order_through_run(tools):
    text = tools.run("place_order", {"product_url": SARDINES, "leave_others_unset": True})
    assert text.startswith("Order placed.")


def test_description_button_is_clickable(tools):
    text = tools.open_page(SARDINES)
    number = re.search(r"Description \[(\d+)\]", text).group(1)
    tools.click(int(number))
    assert "/Description/" in tools.page.url


def test_fill_and_submit_news_search(tools):
    text = tools.open_page(NEWS)
    field = re.search(r'field q "" \[(\d+)\]', text).group(1)
    button = re.search(r"Go \[(\d+)\]", text).group(1)
    confirmation = tools.run("fill", {"number": int(field), "text": "Mattel"})
    assert "Mattel" in confirmation
    results = tools.click(int(button))
    assert 'Search for: "Mattel" - Found' in results


def test_fill_unknown_number(tools):
    tools.open_page(NEWS)
    assert tools.fill(99999, "x").startswith("ERROR:")


def test_fill_a_link_is_an_error(tools):
    tools.open_page(NEWS)
    assert tools.run("fill", {"number": 1, "text": "x"}).startswith("ERROR:")


def test_quoted_option_values_can_be_ordered(tools):
    urls = watch_requests(tools)
    wanted = {"color": "aubergine", "size": '51"x63"'}
    assert tools.place_order(QUOTED_SIZES, wanted).startswith("Order placed.")
    assert ordered_options(urls) == wanted


def test_only_some_options_with_the_flag(tools):
    urls = watch_requests(tools)
    partial = tools.place_order(SHIRT, {"color": "black"}, leave_others_unset=True)
    assert ordered_options(urls) == {"color": "black"}
    assert "Options: color=black" in partial and "Options left unset: size" in partial

    full = tools.place_order(SHIRT, {"color": "black", "size": "small"})
    assert "Options left unset: none" in full
    assert code(partial) != code(full)


@pytest.mark.parametrize("options", [{"color": "pink"}, {"fit": "slim"}])
def test_given_options_are_checked_even_with_the_flag(tools, options):
    urls = watch_requests(tools)
    text = tools.place_order(SHIRT, options, leave_others_unset=True)
    assert text.startswith("NOT ORDERED:")
    assert orders_in(urls) == []


def test_missing_options_say_what_to_do(tools):
    text = tools.place_order(SHIRT, {"color": "black"})
    assert "question specifies" in text and "leave_others_unset" in text


def test_schema_has_the_new_parameter():
    schema = [tool for tool in TOOL_SCHEMAS if tool["name"] == "place_order"][0]
    assert set(schema["input_schema"]["properties"]) == {
        "product_url",
        "options",
        "leave_others_unset",
    }


def test_click_refuses_the_buy_button(tools):
    urls = watch_requests(tools)
    text = tools.open_page(SARDINES)
    number = re.search(r"BUY NOW \[(\d+)\]", text).group(1)
    assert tools.click(int(number)) == "ERROR: to buy, use place_order"
    assert orders_in(urls) == []


def test_option_names_ignore_case_and_spaces(tools):
    text = tools.place_order(SHIRT, {" Color ": "black", "SIZE": "small"})
    assert "Options: color=black, size=small" in text


def test_same_option_given_twice_is_refused(tools):
    urls = watch_requests(tools)
    text = tools.place_order(SHIRT, {"color": "black", "Color": "gray", "size": "small"})
    assert text.startswith("NOT ORDERED:") and "twice" in text
    assert orders_in(urls) == []


@pytest.mark.parametrize("options", ['{"color": "black"}', ["black"], ""])
def test_options_that_are_not_an_object(tools, options):
    urls = watch_requests(tools)
    text = tools.run("place_order", {"product_url": SHIRT, "options": options})
    assert text.startswith("ERROR: options must be an object") and "nothing was ordered" in text
    assert orders_in(urls) == []


def test_navigation_waits_use_the_short_limit(page, monkeypatch):
    monkeypatch.setattr(agent.tools, "TIMEOUT_MS", 500)
    tools = BrowserTools(page, "test-read")
    start = time.monotonic()
    with pytest.raises(Exception):
        with tools.page.expect_navigation():
            pass
    with pytest.raises(Exception):
        tools.page.wait_for_url("**/done/**")
    assert time.monotonic() - start < 5


def test_failure_after_pressing_buy(tools):
    tools.page.route("**/done/**", lambda route: route.abort())
    text = tools.place_order(SARDINES)
    assert text.startswith("ERROR:") and "may have been sent" in text
    assert "again" in text and "nothing was ordered" not in text


def test_confirmation_without_code_warns_not_to_repeat(tools):
    serve_page(tools, "**/done/**", "<p>Thank you</p>")
    text = tools.place_order(SARDINES)
    assert "may have been sent" in text


def test_buy_button_that_cannot_be_pressed(page, monkeypatch):
    monkeypatch.setattr(agent.tools, "TIMEOUT_MS", 500)
    tools = BrowserTools(page, "test-read")
    urls = watch_requests(tools)
    html = (
        '<form action="/done/test-read/B07BBQDRDR/%7B%7D" method="post">'
        "<button disabled>Buy</button></form>"
    )
    serve_page(tools, "**/item_page/**", html)
    text = tools.place_order(SARDINES)
    assert text.startswith("ERROR:") and "nothing was ordered" in text.lower()
    assert orders_in(urls) == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"product_url": "https://example.com"},
        {"product_url": SARDINES, "without_options": True},
        {},
    ],
    ids=["external url", "old parameter", "no url"],
)
def test_every_failure_says_nothing_was_ordered(tools, arguments):
    text = tools.run("place_order", arguments)
    assert text.startswith("ERROR:") and "nothing was ordered" in text.lower()


DONE_URL = SHOP + "/done/abc/B07BBQDRDR/%7B%7D"
REFUSED = "ERROR: to buy, use place_order"


@pytest.mark.parametrize(
    "url",
    [
        DONE_URL,
        DONE_URL.replace("/done/", "//done/"),
        DONE_URL.replace("/done/", "/%64one/"),
        DONE_URL.replace("/done/", "/abc/../done/"),
    ],
    ids=["plain", "double slash", "encoded letter", "dot segments"],
)
def test_open_page_refuses_done_urls(tools, url):
    urls = watch_requests(tools)
    assert tools.run("open_page", {"url": url}) == REFUSED
    assert orders_in(urls) == []


def test_page_exists_refuses_done_urls(tools, monkeypatch):
    urls = []
    # page.request is not seen by page events, so its calls are recorded here and not sent.
    monkeypatch.setattr(tools.page.request, "get", lambda url, **options: urls.append(url))
    assert tools.run("page_exists", {"url": DONE_URL}) == REFUSED
    assert orders_in(urls) == []


@pytest.mark.parametrize("target", ["_self", "_blank"], ids=["link", "popup"])
def test_link_to_done_url_is_refused(tools, target):
    finished = []
    tools.page.context.on("requestfinished", lambda request: finished.append(request.url))
    tools.page.set_content(f'<a href="{DONE_URL}" target="{target}">go</a>')
    tools.find_in_page("go")
    assert tools.run("click", {"number": 1}) == REFUSED
    assert orders_in(finished) == []
    assert len(tools.page.context.pages) == 1
