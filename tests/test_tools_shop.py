import re

import pytest

from twkit import Sites

URLS = Sites().urls
NEWS = URLS["news"]
WIKI = URLS["wiki"]
SHOP = URLS["shop"].removesuffix("/abc")

SARDINES = SHOP + "/item_page/abc/B07BBQDRDR/%5B'sardine'%5D/1/%7B%7D"
SHIRT = SHOP + "/item_page/abc/B09QQP3356/%5B'shirt'%5D/1/%7B%7D"
SHIRT_IN_GRAY = SHIRT.replace("%7B%7D", "%7B'color':%20'gray'%7D")


def code(text):
    return re.search(r"Confirmation code: ([A-Z0-9]{10})", text).group(1)


def watch_orders(tools):
    orders = []

    def remember(request):
        if "/done/" in request.url:
            orders.append(request.url)

    tools.page.on("request", remember)
    return orders


def serve_page(tools, url_pattern, html):
    def answer(route):
        route.fulfill(content_type="text/html", body=html)

    tools.page.route(url_pattern, answer)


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
    orders = watch_orders(tools)
    text = tools.place_order(SHIRT, {"color": "black"})
    assert text.startswith("NOT ORDERED:") and "size" in text and "xx-large" in text
    assert orders == []


def test_unknown_value_is_refused(tools):
    orders = watch_orders(tools)
    text = tools.place_order(SHIRT, {"color": "pink", "size": "small"})
    assert text.startswith("NOT ORDERED:") and "light blue" in text
    assert orders == []


def test_unknown_option_name_is_refused(tools):
    orders = watch_orders(tools)
    text = tools.place_order(SHIRT, {"color": "black", "size": "small", "fit": "slim"})
    assert text.startswith("NOT ORDERED:") and "fit" in text and "xx-large" in text
    assert orders == []


def test_options_on_a_product_without_options(tools):
    orders = watch_orders(tools)
    text = tools.place_order(SARDINES, {"color": "black"})
    assert text.startswith("NOT ORDERED:") and "no options" in text
    assert orders == []


def test_options_change_the_code(tools):
    small = code(tools.place_order(SHIRT, {"color": "black", "size": "small"}))
    large = code(tools.place_order(SHIRT, {"color": "Black", "size": "large"}))
    none = code(tools.place_order(SHIRT, without_options=True))
    assert len({small, large, none}) == 3


def test_answer_names_product_and_options(tools):
    text = tools.place_order(SHIRT, {"color": "Light Blue", "size": "small"})
    assert "B09QQP3356" in text and "color=light blue, size=small" in text


def test_options_already_in_the_url_are_dropped(tools):
    orders = watch_orders(tools)
    clean = code(tools.place_order(SHIRT, without_options=True))
    assert code(tools.place_order(SHIRT_IN_GRAY, without_options=True)) == clean

    text = tools.place_order(SHIRT_IN_GRAY, {"size": "small"})
    assert text.startswith("NOT ORDERED:")
    assert len(orders) == 2 and "gray" not in "".join(orders)


def test_options_with_without_options_is_an_error(tools):
    orders = watch_orders(tools)
    text = tools.place_order(SHIRT, {"color": "black"}, without_options=True)
    assert text.startswith("ERROR:")
    assert orders == []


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
    orders = watch_orders(tools)
    assert tools.place_order(url).startswith("ERROR:")
    assert orders == []


def test_option_value_that_breaks_the_route(tools):
    orders = watch_orders(tools)
    broken_url = "/item_page/test-read/B07BBQDRDR/x/1/%7B'color':%20'a/b'%7D"
    serve_page(tools, "**/B07BBQDRDR/**/%7B%7D", fake_product(broken_url))
    assert tools.place_order(SARDINES, {"color": "a/b"}).startswith("ERROR:")
    assert orders == []


def test_buy_form_without_the_chosen_option(tools):
    orders = watch_orders(tools)
    same_page = "/item_page/test-read/B07BBQDRDR/x/1/other"
    serve_page(tools, "**/item_page/**", fake_product(same_page))
    assert tools.place_order(SARDINES, {"color": "a/b"}).startswith("ERROR:")
    assert orders == []


def test_confirmation_page_without_code(tools):
    serve_page(tools, "**/done/**", "<p>Thank you</p>")
    assert tools.place_order(SARDINES).startswith("ERROR:")


def test_order_through_run(tools):
    text = tools.run("place_order", {"product_url": SARDINES, "without_options": True})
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
