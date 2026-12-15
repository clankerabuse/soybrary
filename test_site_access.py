import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import scraper


class SiteAccessTests(unittest.IsolatedAsyncioTestCase):
    async def test_visible_window_waits_for_api_after_title_changes(self):
        hidden = MagicMock()
        visible = MagicMock()
        hidden.close = AsyncMock()
        visible.close = AsyncMock()
        hidden_page = MagicMock()
        hidden_page.goto = AsyncMock(return_value=SimpleNamespace(status=403))
        visible_page = MagicMock()
        visible_page.goto = AsyncMock(return_value=SimpleNamespace(status=200))
        visible_page.title = AsyncMock(return_value="Soybooru")
        visible_page.evaluate = AsyncMock(side_effect=[
            {"status": 403, "data": None},
            {"status": 200, "data": {"id": 1}},
        ])
        for browser, page in ((hidden, hidden_page), (visible, visible_page)):
            context = MagicMock()
            context.new_page = AsyncMock(return_value=page)
            browser.new_context = AsyncMock(return_value=context)
        playwright = MagicMock()
        playwright.chromium.launch = AsyncMock(side_effect=[hidden, visible])
        with patch.object(scraper.asyncio, "sleep", new_callable=AsyncMock):
            async with scraper.open_scrape_page(playwright) as page:
                self.assertIs(page, visible_page)
                visible.close.assert_not_awaited()
        self.assertEqual(visible_page.evaluate.await_count, 2)
        visible.close.assert_awaited_once()

    async def test_visible_browser_after_headless_denial(self):
        hidden = MagicMock()
        visible = MagicMock()
        hidden.close = AsyncMock()
        visible.close = AsyncMock()
        hidden_page = MagicMock()
        hidden_page.goto = AsyncMock(return_value=SimpleNamespace(status=403))
        visible_page = MagicMock()
        visible_page.goto = AsyncMock(return_value=SimpleNamespace(status=403))
        visible_page.title = AsyncMock(side_effect=["Just a moment...", "Soybooru"])
        visible_page.evaluate = AsyncMock(return_value={"status": 404, "data": None})
        for browser, page in ((hidden, hidden_page), (visible, visible_page)):
            context = MagicMock()
            context.new_page = AsyncMock(return_value=page)
            browser.new_context = AsyncMock(return_value=context)
        playwright = MagicMock()
        playwright.chromium.launch = AsyncMock(side_effect=[hidden, visible])
        notify = AsyncMock()
        with patch.object(scraper.asyncio, "sleep", new_callable=AsyncMock):
            async with scraper.open_scrape_page(playwright, notify) as page:
                self.assertIs(page, visible_page)
        hidden.close.assert_awaited_once()
        visible.close.assert_awaited_once()
        self.assertEqual(
            playwright.chromium.launch.await_args_list[1].kwargs,
            {"headless": False, "args": ["--disable-blink-features=AutomationControlled"]},
        )
        self.assertTrue(any("verification" in call.args[1]["message"]
                            for call in notify.await_args_list))

    async def test_denial_stops_worker_without_saving_failure(self):
        client = MagicMock()
        client.get_json = AsyncMock(return_value={"status": 403, "data": None})
        database = MagicMock()
        database.get_post_status.return_value = None
        with patch.object(scraper, "db", database), \
             patch.object(scraper, "is_backfill_exhausted", return_value=False):
            with self.assertRaises(scraper.SiteAccessError):
                await scraper.scrape_post(client, 1)
        database.save_post.assert_not_called()

        queue = asyncio.Queue()
        async def failing_worker():
            raise scraper.SiteAccessError("denied")

        task = asyncio.create_task(failing_worker())
        with self.assertRaises(scraper.SiteAccessError):
            await scraper.wait_for_workers(queue, [task])
