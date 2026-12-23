import pytest
from playwright.sync_api import sync_playwright

from agent.tools import BrowserTools


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    new_page = browser.new_page()
    yield new_page
    new_page.context.close()


@pytest.fixture
def tools(page):
    return BrowserTools(page, "test-read")


@pytest.fixture
def local_page_tools(tools):
    tools.page.set_content("<p>The relationship. A ship sank.</p>")
    return tools
