"""The browser tools the model uses to read and search the Wiki, News and Shop sites."""

import ast
import base64
import math
import posixpath
import re
from urllib.parse import quote, unquote, urljoin, urlsplit

from twkit import Sites

PART_SIZE = 8000
TIMEOUT_MS = 10_000
POPUP_WAIT_MS = 300
SHOP_CAP = 50
NEWS_CAP = 1000
WIKI_CAP = 20
MAX_SENTENCES = 10
MAX_SENTENCE_LENGTH = 300
MAX_TITLE_LENGTH = 100

TINY_GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")

DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"
PRICE_PATTERN = r"\$\d[\d,.]*(?: to \$\d[\d,.]*)?"

# The pages repeat the query before the total, so each pattern includes the words around it.
NEWS_TOTAL_PATTERN = r'" - Found (\d[\d,]*) results?'
SHOP_TOTAL_PATTERN = r"(?:Showing \d+-\d+ of|Total results:) (\d[\d,]*)"

NEWS_LINKS = 'a[href^="/news/"]'
SHOP_LINKS = 'a[href*="/item_page/"]'
OPTION_RADIOS = 'input[type="radio"]'
BUY_FORM = 'form[action*="/done/"]'
# A line of its own, so that a product id or a word inside a sentence is not taken for the code.
CODE_PATTERN = r"(?m)^\s*([A-Z0-9]{10})\s*$"
# How the shop writes "no options chosen" at the end of a product URL: a quoted {}.
NO_OPTIONS_SEGMENT = "%7B%7D"
BUY_REFUSAL = "to buy, use place_order"
# The session is the first part of a shop path, or the one right after the route name.
SHARED_SESSION_IN_PATH = r"^(/[a-z_]+)?/abc(?=/|$)"

# Returns the visible text of the page and tags every clickable element with a number.
NUMBER_ELEMENTS_JS = r"""() => {
  document.querySelectorAll('[data-agent-id]').forEach(el => el.removeAttribute('data-agent-id'));
  let count = 0;
  let text = '';

  function addNumber(el, label) {
    count += 1;
    el.setAttribute('data-agent-id', count);
    text += label.replace(/\s+/g, ' ').trim() + ' [' + count + ']';
  }

  function visit(node) {
    if (node.nodeType === Node.TEXT_NODE) text += node.textContent.replace(/\s+/g, ' ');
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const tag = node.tagName;
    const style = getComputedStyle(node);
    if (style.display === 'none' || style.visibility === 'hidden') return;
    if (['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(tag)) return;
    if (tag === 'BR') text += '\n';

    if (tag === 'BUTTON' || (tag === 'A' && node.hasAttribute('href'))) {
      const image = node.querySelector('img[alt]');
      const label = node.innerText.trim() || node.getAttribute('aria-label') || (image && image.alt);
      if (!label) return;
      // A link gets no extra space, or words like anti<a>matter</a> would be split.
      if (tag === 'BUTTON' || /^\s/.test(node.textContent)) text += ' ';
      addNumber(node, label);
      if (tag === 'A' && /\s$/.test(node.textContent)) text += ' ';
      return;
    }
    if (tag === 'INPUT' && node.type === 'hidden') return;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) text += ' ';
    if (tag === 'INPUT' && (node.type === 'submit' || node.type === 'button')) {
      addNumber(node, node.value || node.type);
      return;
    }
    if (tag === 'INPUT' && (node.type === 'radio' || node.type === 'checkbox')) {
      addNumber(node, node.type + ' ' + node.name + '=' + node.value + (node.checked ? ' (checked)' : ''));
      return;
    }
    if (tag === 'INPUT' || tag === 'TEXTAREA') {
      addNumber(node, 'field ' + node.name + ' "' + node.value + '"');
      return;
    }
    if (tag === 'SELECT') {
      const options = Array.from(node.options, option => option.text).join(' | ');
      addNumber(node, 'select ' + node.name + ' (' + options + ')');
      return;
    }

    const isCell = style.display === 'table-cell';
    const isBlock = !isCell && !style.display.startsWith('inline');
    if (isBlock) text += '\n';
    node.childNodes.forEach(visit);
    if (isBlock) text += '\n';
    if (isCell) text += ' ';
  }

  visit(document.body);
  return text;
}"""

# For each result link, climbs to the box that also holds its date or price,
# without ever reaching a box that contains another result.
READ_RESULTS_JS = """([selector, pattern]) =>
  Array.from(document.querySelectorAll(selector), link => {
    const onlyThisResult = box =>
      Array.from(box.querySelectorAll(selector)).every(other => other.href === link.href);
    let box = link;
    while (!new RegExp(pattern).test(box.innerText)
        && box.parentElement && onlyThisResult(box.parentElement)) {
      box = box.parentElement;
    }
    return {url: link.href, title: link.innerText.trim(), context: box.innerText};
  })
"""


def _text_schema(description):
    return {"type": "string", "description": description}


def _number_schema(description):
    return {"type": "integer", "description": description}


def _boolean_schema(description):
    return {"type": "boolean", "description": description}


def _options_schema(description):
    return {
        "type": "object",
        "additionalProperties": {"type": "string"},
        "description": description,
    }


def _tool_schema(name, description, properties, required):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


TOOL_SCHEMAS = [
    _tool_schema(
        "open_page",
        "Open a URL of the Wiki, News or Shop site and read its text. Links, buttons and "
        "fields are followed by a number like [6] that click accepts. Long pages are split "
        "into parts.",
        {
            "url": _text_schema("Full URL"),
            "part": _number_schema("Part to read, from 1"),
        },
        ["url"],
    ),
    _tool_schema(
        "search",
        "Search one site. Returns numbered results with their URLs, the total and the number "
        "of pages. These result numbers are positions, not numbers for click. The wiki search "
        "only matches titles; news results have a date; shop results have a price. News and "
        "shop searches also leave the results page open.",
        {
            "site": {"type": "string", "enum": ["wiki", "news", "shop"]},
            "query": _text_schema("Words to search for"),
            "page": _number_schema("Result page, from 1"),
        },
        ["site", "query"],
    ),
    _tool_schema(
        "find_in_page",
        "Find a word or phrase in the whole current page (all parts). Counts whole-word "
        "matches separately from matches inside other words and shows some sentences.",
        {"text": _text_schema("Word or phrase, case is ignored")},
        ["text"],
    ),
    _tool_schema(
        "page_exists",
        "Check whether a URL exists without leaving the current page.",
        {"url": _text_schema("Full URL")},
        ["url"],
    ),
    _tool_schema(
        "click",
        "Click the element with this number on the current page, then read the resulting page.",
        {"number": _number_schema("Number shown in square brackets")},
        ["number"],
    ),
    _tool_schema(
        "fill",
        "Write text in the field with this number on the current page. It does not submit "
        "the form: click its button afterwards.",
        {
            "number": _number_schema("Number of the field, shown in square brackets"),
            "text": _text_schema("Text to write, it replaces what is in the field"),
        },
        ["number", "text"],
    ),
    _tool_schema(
        "place_order",
        "Buy one product of the shop and get the confirmation code. Use it only when the "
        "question asks for an order. Pass the options that the question specifies. If it "
        "does not specify some or all of them, set leave_others_unset to true instead of "
        "picking values yourself. Nothing is ordered if a given option does not exist, or "
        "if options are missing and leave_others_unset is false: the answer then lists "
        "the available values.",
        {
            "product_url": _text_schema("URL of the product page"),
            "options": _options_schema(
                'Option names and values as shown on the product page, like {"color": "red"}'
            ),
            "leave_others_unset": _boolean_schema(
                "Order with only the given options and leave all other options unchosen"
            ),
        },
        ["product_url"],
    ),
]


class BrowserTools:
    def __init__(self, page, shop_session: str):
        # The shop treats ids containing "fixed" in a special way.
        if "fixed" in shop_session:
            raise ValueError("the shop session name must not contain 'fixed'")
        self.page = page
        self.shop_session = shop_session
        self.shop_is_open = False
        self.blocked_url = None

        urls = Sites().urls
        self.wiki_url = urls["wiki"]
        self.news_url = urls["news"]
        self.shop_url = urls["shop"].removesuffix("/abc")
        self.allowed_hosts = {urlsplit(url).netloc for url in urls.values()}

        self.popups = []
        page.on("popup", self._remember_popup)
        page.set_default_timeout(TIMEOUT_MS)
        page.set_default_navigation_timeout(TIMEOUT_MS)
        # Routing the context, not only the page, also covers popups.
        page.context.route("**/*", self._filter_request)

    def open_page(self, url: str, part: int = 1) -> str:
        self.page.goto(self._prepare_url(url))
        return self._read_part(int(part))

    def click(self, number: int) -> str:
        element = self._numbered_element(number)
        if element.count() == 0:
            return self._missing_element(number)
        # Buying only through place_order keeps its checks from being skipped.
        if self._is_in_buy_form(element):
            return f"ERROR: {BUY_REFUSAL}"

        self.popups.clear()
        self.blocked_url = None
        url_before = self.page.url
        element.click()
        # A new tab is reported slightly after the click returns.
        self.page.wait_for_timeout(POPUP_WAIT_MS)

        if self.blocked_url and self._is_done_url(self.blocked_url):
            self._close_popups()
            return f"ERROR: {BUY_REFUSAL}"
        if self.popups:
            popup = self.popups[0]
            popup.wait_for_load_state()
            url = popup.url
            popup.close()
            self.page.goto(self._prepare_url(url))
        elif self.blocked_url and self.page.url == url_before:
            return (
                f"ERROR: that link leads to {self.blocked_url}, which is not allowed. "
                "You are still on the same page."
            )
        self.page.wait_for_load_state()
        return self._read_part(1)

    def fill(self, number: int, text: str) -> str:
        element = self._numbered_element(number)
        if element.count() == 0:
            return self._missing_element(number)
        element.fill(str(text))
        return f'Wrote "{text}" in field [{number}]. To submit, click the button of the form.'

    def place_order(
        self, product_url: str, options: dict | None = None, leave_others_unset: bool = False
    ) -> str:
        if options is None:
            options = {}
        if not isinstance(options, dict):
            return 'ERROR: options must be an object like {"color": "red"}, nothing was ordered'
        try:
            return self._order_product(product_url, options, leave_others_unset)
        except Exception as error:
            # _buy handles its own failures, so here the button was never pressed.
            return f"ERROR: {self._error_message(error)}. Nothing was ordered."

    def find_in_page(self, text: str) -> str:
        wanted = " ".join(text.split())
        if not wanted:
            return "ERROR: the text to find is empty"

        page_text = re.sub(r" \[\d+\]", "", self._page_text())
        pattern = re.escape(wanted)
        total = len(re.findall(pattern, page_text, re.IGNORECASE))
        whole = len(re.findall(rf"(?<!\w){pattern}(?!\w)", page_text, re.IGNORECASE))
        lines = [
            f'"{wanted}" - whole word: {whole}, inside other words: {total - whole}'
        ]

        for sentence in re.split(r"(?<=[.!?]) |\n", page_text):
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match and len(lines) <= MAX_SENTENCES:
                start = max(0, match.start() - MAX_SENTENCE_LENGTH // 2)
                lines.append(
                    "- " + sentence[start : start + MAX_SENTENCE_LENGTH].strip()
                )
        return "\n".join(lines)

    def page_exists(self, url: str) -> str:
        url = self._prepare_url(url)
        status = self.page.request.get(url, timeout=TIMEOUT_MS).status
        if status == 404:
            return f"NOT FOUND (404): {url}"
        if status >= 400:
            return f"ERROR: the site answered {status} for {url}"
        return f"EXISTS: {url}"

    def search(self, site: str, query: str, page: int = 1) -> str:
        page = int(page)
        if page < 1:
            return "ERROR: page starts from 1"
        if site == "wiki":
            return self._search_wiki(query, page)
        if site == "news":
            return self._search_news(query, page)
        if site == "shop":
            return self._search_shop(query, page)
        return 'ERROR: site must be "wiki", "news" or "shop"'

    def run(self, name: str, arguments: dict) -> str:
        tools = {
            "open_page": self.open_page,
            "search": self.search,
            "find_in_page": self.find_in_page,
            "page_exists": self.page_exists,
            "click": self.click,
            "fill": self.fill,
            "place_order": self.place_order,
        }
        if name not in tools:
            return f"ERROR: unknown tool {name}"
        try:
            return tools[name](**arguments)
        except Exception as error:
            message = f"ERROR: {self._error_message(error)}"
            # place_order catches its own errors: only bad arguments can arrive here.
            if name == "place_order":
                message += ". Nothing was ordered."
            return message

    def _error_message(self, error):
        # Playwright errors carry a long call log that would only waste tokens.
        lines = str(error).strip().splitlines()
        return lines[0] if lines else type(error).__name__

    def _numbered_element(self, number):
        return self.page.locator(f'[data-agent-id="{int(number)}"]')

    def _missing_element(self, number):
        return f"ERROR: there is no element [{number}] on this page, read it again with open_page"

    def _is_in_buy_form(self, element):
        return element.evaluate("(el, form) => el.closest(form) !== null", BUY_FORM)

    def _order_product(self, product_url, options, leave_others_unset):
        url = self._clean_product_url(product_url)
        if url is None:
            return "ERROR: this is not the URL of a shop product page, nothing was ordered"
        self.page.goto(url)
        if not self._is_on_product(url):
            return "ERROR: this product page cannot be opened, nothing was ordered"

        available = self._read_options()
        chosen, problem = self._match_options(options, available)
        if problem is None and not leave_others_unset:
            problem = self._find_missing(chosen, available)
        if problem:
            return self._refuse_order(problem, available)
        if not self._choose_options(url, chosen):
            return "ERROR: the shop did not keep the chosen options, nothing was ordered"
        return self._buy(url, chosen, available)

    def _clean_product_url(self, product_url):
        url = self._prepare_url(product_url)
        parts = urlsplit(url)
        # /item_page/<session>/<ASIN>/<keywords>/<page>/<options>
        segments = parts.path.split("/")
        is_shop = parts.netloc == urlsplit(self.shop_url).netloc
        if not is_shop or len(segments) != 7 or segments[1] != "item_page":
            return None
        # Options already in the URL would be ordered without being asked for.
        segments[6] = NO_OPTIONS_SEGMENT
        return parts._replace(path="/".join(segments)).geturl()

    def _is_on_product(self, product_url):
        product_path = urlsplit(product_url).path.split("/")[:4]
        current_path = urlsplit(self.page.url).path.split("/")[:4]
        return current_path == product_path and self.page.locator(BUY_FORM).count() == 1

    def _read_options(self):
        options = {}
        for radio in self.page.locator(OPTION_RADIOS).all():
            name = radio.get_attribute("name")
            options.setdefault(name, []).append(radio.get_attribute("value"))
        return options

    def _match_options(self, options, available):
        # The shop needs names and values spelled exactly as on the page.
        chosen = {}
        for given_name, given_value in options.items():
            name = self._find_match(given_name, available)
            if name is None:
                return chosen, f"there is no option '{given_name}'"
            if name in chosen:
                return chosen, f"option '{name}' is given twice"
            value = self._find_match(given_value, available[name])
            if value is None:
                return chosen, f"'{given_value}' is not a value of {name}"
            chosen[name] = value
        return chosen, None

    def _find_match(self, wanted, texts):
        for text in texts:
            if text.strip().lower() == str(wanted).strip().lower():
                return text
        return None

    def _unset_options(self, chosen, available):
        return [name for name in available if name not in chosen]

    def _find_missing(self, chosen, available):
        missing = self._unset_options(chosen, available)
        if not missing:
            return None
        return (
            f"no value given for {', '.join(missing)}. If the question specifies a value, "
            "give it in options, otherwise set leave_others_unset to true"
        )

    def _refuse_order(self, problem, available):
        lines = [f"NOT ORDERED: {problem}."]
        if not available:
            lines.append("This product has no options, call place_order without options.")
        else:
            lines.append("Available options:")
        for name, values in available.items():
            lines.append(f"{name}: {', '.join(values)}")
        return "\n".join(lines)

    def _choose_options(self, product_url, chosen):
        for name, value in chosen.items():
            if not self._choose_option(name, value):
                return False
        # A value with "/" for example breaks the shop page, so check before buying.
        return self._is_on_product(product_url) and self._options_in_buy_form() == chosen

    def _choose_option(self, name, value):
        # Comparing attributes avoids building a selector from values that contain quotes.
        for radio in self.page.locator(OPTION_RADIOS).all():
            if radio.get_attribute("name") == name and radio.get_attribute("value") == value:
                # Not a click: with a quote in some value the shop script fails and the
                # radios stop reacting. Opening data-url is all that a click would do.
                self.page.goto(urljoin(self.page.url, radio.get_attribute("data-url")))
                return True
        return False

    def _options_in_buy_form(self):
        action = self.page.locator(BUY_FORM).get_attribute("action")
        # /done/<session>/<ASIN>/<options>, where the options may contain more slashes.
        options_text = unquote(action.split("/", 4)[4])
        return ast.literal_eval(options_text)

    def _buy(self, url, chosen, available):
        button = self.page.locator(BUY_FORM).locator('button, input[type="submit"]')
        # A trial click fails without pressing if the button cannot be used.
        button.click(trial=True)
        product = self.page.title()
        code = self._press_and_read_code(button)
        if code is None:
            return (
                "ERROR: the buy button was pressed, so the order may have been sent, but no "
                "confirmation code could be read. Do not call place_order again blindly: "
                "first check the current page with find_in_page."
            )
        unset = ", ".join(self._unset_options(chosen, available)) or "none"
        return (
            f"Order placed. Confirmation code: {code}\n"
            f"Product: {product}\n"
            f"URL: {url}\n"
            f"Options: {self._describe_options(chosen)}\n"
            f"Options left unset: {unset}"
        )

    def _press_and_read_code(self, button):
        try:
            button.click()
            self.page.wait_for_url("**/done/**")
            codes = re.findall(CODE_PATTERN, self.page.inner_text("body"))
        except Exception:
            return None
        if len(codes) != 1:
            return None
        return codes[0]

    def _describe_options(self, chosen):
        if not chosen:
            return "none"
        return ", ".join(f"{name}={value}" for name, value in chosen.items())

    def _remember_popup(self, popup):
        self.popups.append(popup)

    def _filter_request(self, route):
        request = route.request
        is_local = urlsplit(request.url).netloc in self.allowed_hosts
        # A GET on a /done/ URL completes an order. The buy button of place_order sends a POST.
        is_done_visit = request.method == "GET" and self._is_done_url(request.url)
        if request.is_navigation_request() and (not is_local or is_done_visit):
            self.blocked_url = request.url
            # "aborted" keeps the current page instead of showing the browser error page.
            route.abort("aborted")
        elif not is_local or request.resource_type in ("media", "font"):
            route.abort()
        elif request.resource_type == "image":
            # An aborted image makes the shop retry it forever and the page never loads.
            route.fulfill(content_type="image/gif", body=TINY_GIF)
        else:
            route.fallback()

    def _prepare_url(self, url):
        # page.request skips the route filter, so the host is checked here too.
        parts = urlsplit(url)
        if parts.netloc not in self.allowed_hosts:
            raise ValueError("only URLs of the Wiki, News and Shop sites are allowed")
        if parts.netloc != urlsplit(self.shop_url).netloc:
            return url

        if self._is_done_url(url):
            raise ValueError(BUY_REFUSAL)

        self._open_shop_session()
        # The shop redirects its bare root to the shared session.
        if parts.path in ("", "/"):
            path = f"/{self.shop_session}"
        else:
            path = re.sub(SHARED_SESSION_IN_PATH, rf"\g<1>/{self.shop_session}", parts.path)
        return parts._replace(path=path).geturl()

    def _is_done_url(self, url):
        parts = urlsplit(url)
        if parts.netloc != urlsplit(self.shop_url).netloc:
            return False
        # Decoded and normalized, so that "%64one" or "a/../done" are recognized too.
        path = posixpath.normpath(unquote(parts.path))
        return path.lstrip("/").split("/")[0] == "done"

    def _close_popups(self):
        for popup in self.popups:
            popup.close()

    def _open_shop_session(self):
        # The shop answers with an error until the session home has been visited.
        if not self.shop_is_open:
            self.page.request.get(
                f"{self.shop_url}/{self.shop_session}", timeout=TIMEOUT_MS
            )
            self.shop_is_open = True

    def _page_text(self):
        raw_text = self.page.evaluate(NUMBER_ELEMENTS_JS)
        lines = [" ".join(line.split()) for line in raw_text.splitlines()]
        return "\n".join(line for line in lines if line)

    def _read_part(self, part):
        parts = self._split_into_parts(self._page_text())
        if not 1 <= part <= len(parts):
            return f"ERROR: this page has {len(parts)} parts"
        header = f"Title: {self.page.title()}\nURL: {self.page.url}\nPart {part} of {len(parts)}"
        return header + "\n\n" + parts[part - 1]

    def _split_into_parts(self, text):
        parts = []
        while len(text) > PART_SIZE:
            cut = self._find_cut(text)
            parts.append(text[:cut])
            text = text[cut:].lstrip()
        parts.append(text)
        return parts

    def _find_cut(self, text):
        # A line break is best, but not one so early that the part is almost empty.
        cut = text.rfind("\n", PART_SIZE // 2, PART_SIZE + 1)
        if cut != -1:
            return cut
        cut = text.rfind(" ", 0, PART_SIZE + 1)
        # Keep a number like [6] in the same part as its label.
        if text[cut + 1:cut + 2] == "[":
            cut = text.rfind(" ", 0, cut)
        return cut if cut > 0 else PART_SIZE

    def _search_wiki(self, query, page):
        if page > 1:
            return "ERROR: the wiki search has only one page"

        response = self.page.request.get(
            f"{self.wiki_url}/search?q={quote(query, safe='')}", timeout=TIMEOUT_MS
        )
        titles = [result["title"] for result in response.json()]
        lines = []

        if self.page_exists(f"{self.wiki_url}/wiki/{quote(query)}").startswith(
            "EXISTS"
        ):
            exact = query
            for title in titles:
                if title.lower() == query.lower():
                    exact = title
            titles = [title for title in titles if title.lower() != query.lower()]
            lines.append(
                f"1. {exact} (exact title) - {self.wiki_url}/wiki/{quote(exact)}"
            )

        for title in titles:
            lines.append(
                f"{len(lines) + 1}. {title} - {self.wiki_url}/wiki/{quote(title)}"
            )

        summary = (
            f'Wiki search "{query}": {len(lines)} results. Only titles containing the text '
            f"are matched, at most {WIKI_CAP} plus the exact title."
        )
        return "\n".join([summary] + lines)

    def _search_news(self, query, page):
        search_url = f"{self.news_url}/search?q={quote(query, safe='')}&page="
        # Page 1 is always read first: it tells the page size, which changes between
        # UI versions, and the news site silently shows its last page for larger numbers.
        self.page.goto(search_url + "1")
        total = self._read_total(NEWS_TOTAL_PATTERN)
        if total == 0:
            return f'News search "{query}": 0 results'
        results = self._read_results(NEWS_LINKS, DATE_PATTERN)
        page_size = len(results)
        pages = self._count_pages(total, page_size)
        if page > pages:
            return f"ERROR: page {page} does not exist, the last page is {pages}"
        if page > 1:
            self.page.goto(search_url + str(page))
            results = self._read_results(NEWS_LINKS, DATE_PATTERN)

        lines = [f'News search "{query}": {total} results, page {page} of {pages}']
        first_position = (page - 1) * page_size + 1
        for position, result in enumerate(results, start=first_position):
            lines.append(self._news_line(position, result))
        if total >= NEWS_CAP:
            lines.append(
                f"WARNING: the news search returns at most {NEWS_CAP} results, "
                "the real total may be higher"
            )
        return "\n".join(lines)

    def _search_shop(self, query, page):
        # Same word list the shop builds from its own search form.
        words = query.replace("/", " ").lower().split(" ")
        keywords = quote(str(words), safe="")
        search_url = f"{self.shop_url}/search_results/{self.shop_session}/{keywords}/"

        self._open_shop_session()
        # Page 1 is always read first: it tells the page size.
        self.page.goto(search_url + "1")
        total = self._read_total(SHOP_TOTAL_PATTERN)
        if total == 0:
            return f'Shop search "{query}": 0 results'
        results = self._read_results(SHOP_LINKS, PRICE_PATTERN)
        page_size = len(results)
        pages = self._count_pages(total, page_size)
        if page > pages:
            return f"ERROR: page {page} does not exist, the last page is {pages}"
        if page > 1:
            self.page.goto(search_url + str(page))
            results = self._read_results(SHOP_LINKS, PRICE_PATTERN)

        lines = [f'Shop search "{query}": {total} results, page {page} of {pages}']
        first_position = (page - 1) * page_size + 1
        for position, result in enumerate(results, start=first_position):
            lines.append(self._shop_line(position, result))
        if total >= SHOP_CAP:
            lines.append(
                f"WARNING: the shop returns at most {SHOP_CAP} products, "
                "the real total may be higher"
            )
        return "\n".join(lines)

    def _read_total(self, pattern):
        match = re.search(pattern, self.page.inner_text("body"))
        if not match:
            raise ValueError("cannot read the number of results")
        return int(match.group(1).replace(",", ""))

    def _count_pages(self, total, page_size):
        if page_size == 0:
            raise ValueError("cannot read the results")
        return math.ceil(total / page_size)

    def _news_line(self, position, result):
        date = re.search(DATE_PATTERN, result["context"])
        date_text = f" ({date.group()})" if date else ""
        return f"{position}. {result['title']}{date_text} - {result['url']}"

    def _shop_line(self, position, result):
        title = result["title"]
        price = re.search(PRICE_PATTERN, result["context"].replace(title, ""))
        price_text = price.group() if price else "price unknown"
        return f"{position}. {title[:MAX_TITLE_LENGTH]} - {price_text} - {result['url']}"

    def _read_results(self, selector, pattern):
        links = self.page.evaluate(READ_RESULTS_JS, [selector, pattern])
        # A product is linked more than once (image and title): keep the link with a title.
        results = {}
        for link in links:
            product = re.search(r"/item_page/[^/]+/([^/]+)", link["url"])
            key = product.group(1) if product else link["url"]
            if link["title"]:
                results.setdefault(key, link)
        return list(results.values())
