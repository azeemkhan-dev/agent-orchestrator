"""Record a demo GIF of the live dashboard, driven the way a person testing it would.

The browser runs headless, so screenshots contain no system cursor; a white arrow cursor is
drawn in the page and follows the mouse. The mouse moves like a hand (see `Hand`), typing has
an uneven rhythm with one corrected typo, and while the agents work the cursor looks over the
step cards and the event log.

Usage (with `orchestrator serve` running):
    python scripts/record_demo.py --out docs/demo.gif

For the re-planning demo, start scripts/serve_with_failure.py instead and pass its goal:
    python scripts/record_demo.py --url http://127.0.0.1:8001 --out docs/replan.gif \
        --goal "..." --answer "..."
"""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import random
import time

from PIL import Image
from playwright.async_api import Page, async_playwright

GOAL = (
    "Build two Python utilities in parallel: a thread-safe LRU cache with O(1) get and put "
    "(lru_cache.py) and a token-bucket rate limiter (rate_limiter.py). Use type hints and "
    "check each file parses before saving it, then review both files for bugs. Also "
    "calculate requests per day at 50 requests "
    "per second. Finally, compare both designs and their complexity in a short table."
)

CURSOR_JS = """
(() => {
  const install = () => {
    if (document.getElementById('demo-cursor')) return;
    const c = document.createElement('div');
    c.id = 'demo-cursor';
    c.style.cssText = 'position:fixed;left:-50px;top:-50px;width:22px;height:30px;'
      + 'pointer-events:none;z-index:2147483647;transform:translate(-2px,-2px);'
      + 'filter:drop-shadow(0 1px 2px rgba(0,0,0,.45));transition:transform .08s';
    c.innerHTML = '<svg width="22" height="30" viewBox="0 0 22 30"><path d="M2 2 L2 24 '
      + 'L7.5 18.5 L11.5 27.5 L15 26 L11 17 L19 17 Z" fill="#fff" stroke="#111" '
      + 'stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.body.appendChild(c);
    document.addEventListener('mousemove', e => {
      c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px';
    }, true);
    const press = (s) => () => { c.style.transform = 'translate(-2px,-2px) scale(' + s + ')'; };
    document.addEventListener('mousedown', press(0.85), true);
    document.addEventListener('mouseup', press(1), true);
  };
  if (document.body) install(); else document.addEventListener('DOMContentLoaded', install);
})();
"""


class Recorder:
    """Takes screenshots in the background; identical consecutive frames are merged."""

    def __init__(self, page: Page, interval: float) -> None:
        self.page = page
        self.interval = interval
        self.frames: list[tuple[bytes, float]] = []
        self._task: asyncio.Task[None] | None = None

    async def _loop(self) -> None:
        while True:
            started = time.perf_counter()
            shot = await self.page.screenshot(type="png")
            self.frames.append((shot, time.perf_counter()))
            await asyncio.sleep(max(0.0, self.interval - (time.perf_counter() - started)))

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        assert self._task
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


class Hand:
    """Moves the mouse the way a person testing the page would.

    Movement time grows with distance (Fitts's law), speed follows a minimum-jerk profile
    (accelerate, cruise, slow down), the path bends a little and trembles slightly, long moves
    sometimes overshoot and correct, and clicks land somewhere inside a button rather than
    on its exact center.
    """

    def __init__(self, page: Page, x: float, y: float) -> None:
        self.page = page
        self.x, self.y = x, y

    async def move_to(self, x: float, y: float, speed: float = 1.0) -> None:
        distance = math.dist((self.x, self.y), (x, y))
        if distance < 2:
            return
        if distance > 260 and random.random() < 0.4:  # overshoot, then correct
            over = random.uniform(0.03, 0.08)
            ox = x + (x - self.x) * over + random.gauss(0, 4)
            oy = y + (y - self.y) * over + random.gauss(0, 4)
            await self._stroke(ox, oy, speed)
            await asyncio.sleep(random.uniform(0.05, 0.12))
            await self._stroke(x, y, speed * 1.6)
        else:
            await self._stroke(x, y, speed)

    async def _stroke(self, x: float, y: float, speed: float) -> None:
        x0, y0 = self.x, self.y
        distance = math.dist((x0, y0), (x, y))
        # Fitts's law with a 30 px target, plus a little variation between moves.
        duration = (0.1 + 0.085 * math.log2(distance / 30 + 1)) * random.uniform(0.85, 1.15)
        duration /= speed
        # Cubic Bezier with control points pushed off the straight line, like a wrist arc.
        nx, ny = -(y - y0) / distance, (x - x0) / distance
        bend = random.uniform(-0.18, 0.18) * distance
        c1 = (x0 + (x - x0) * 0.3 + nx * bend, y0 + (y - y0) * 0.3 + ny * bend)
        c2 = (x0 + (x - x0) * 0.75 + nx * bend * 0.4, y0 + (y - y0) * 0.75 + ny * bend * 0.4)
        # Position comes from the clock, not a step count, so a slow browser round trip
        # skips intermediate points instead of stretching the whole movement.
        started = time.perf_counter()
        while (t := (time.perf_counter() - started) / duration) < 1:
            s = 10 * t**3 - 15 * t**4 + 6 * t**5  # minimum-jerk timing
            u = 1 - s
            px = u**3 * x0 + 3 * u**2 * s * c1[0] + 3 * u * s**2 * c2[0] + s**3 * x
            py = u**3 * y0 + 3 * u**2 * s * c1[1] + 3 * u * s**2 * c2[1] + s**3 * y
            tremor = 0.8 * (1 - t)  # steadier as the hand arrives
            await self.page.mouse.move(px + random.gauss(0, tremor), py + random.gauss(0, tremor))
            await asyncio.sleep(0.008)
        await self.page.mouse.move(x, y)
        self.x, self.y = x, y

    async def point_at(self, selector: str, speed: float = 1.0) -> bool:
        """Move to a random spot in the middle of an element. False if it isn't visible."""
        box = await self.page.locator(selector).first.bounding_box()
        if not box or box["width"] < 2 or box["y"] < 0 or box["y"] > self.viewport_height:
            return False
        x = box["x"] + box["width"] * random.uniform(0.3, 0.7)
        y = box["y"] + box["height"] * random.uniform(0.35, 0.65)
        await self.move_to(x, y, speed)
        return True

    @property
    def viewport_height(self) -> float:
        size = self.page.viewport_size
        return size["height"] if size else 810

    async def click(self, selector: str) -> None:
        await self.point_at(selector)
        await asyncio.sleep(random.uniform(0.08, 0.18))  # aim before pressing
        await self.page.mouse.down()
        await asyncio.sleep(random.uniform(0.06, 0.12))
        await self.page.mouse.up()

    async def drift(self) -> None:
        """A small, aimless hand movement."""
        await self.move_to(self.x + random.gauss(0, 25), self.y + random.gauss(0, 18))

    async def scroll(self, total: float) -> None:
        """Wheel flicks that start strong and fade, as with a real scroll wheel."""
        done = 0.0
        while done < total:
            flick = min(total - done, random.uniform(160, 260))
            for share in (0.4, 0.3, 0.18, 0.12):
                await self.page.mouse.wheel(0, flick * share)
                await asyncio.sleep(random.uniform(0.03, 0.06))
            done += flick
            await asyncio.sleep(random.uniform(0.25, 0.6))


async def type_like_a_person(page: Page, text: str, typo_at: int | None = None) -> None:
    """Uneven typing rhythm, short pauses after punctuation, and one corrected typo."""
    for i, ch in enumerate(text):
        if i == typo_at and ch.isalpha():
            await page.keyboard.type(random.choice("asdfghjkl"))
            await asyncio.sleep(random.uniform(0.15, 0.3))  # notice the mistake
            await page.keyboard.press("Backspace")
            await asyncio.sleep(random.uniform(0.08, 0.15))
        await page.keyboard.type(ch)
        delay = random.lognormvariate(math.log(0.03), 0.45)
        if ch in ",.:" and i + 1 < len(text):
            delay += random.uniform(0.15, 0.35)
        elif ch == " " and random.random() < 0.08:
            delay += random.uniform(0.1, 0.3)  # thinking about the next word
        await asyncio.sleep(delay)


async def watch_until(hand: Hand, condition: str, limit_s: float = 300) -> None:
    """Wait for a JS condition while the cursor looks around, like someone watching the run."""
    deadline = time.perf_counter() + limit_s
    while not await hand.page.evaluate(condition):
        if time.perf_counter() > deadline:
            raise TimeoutError(condition)
        roll = random.random()
        if roll < 0.45:
            cards = await hand.page.locator("#dag .card").count()
            if cards:
                await hand.point_at(f"#dag .card >> nth={random.randrange(cards)}")
        elif roll < 0.65:
            await hand.point_at("#log li >> nth=-1")
        elif roll < 0.85:
            await hand.drift()
        await asyncio.sleep(random.uniform(0.4, 1.4))


async def record(
    url: str, out: str, width: int, height: int, interval: float, goal: str = GOAL,
    answer: str = "",
) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        page = await browser.new_page(viewport={"width": width, "height": height})
        await page.add_init_script(CURSOR_JS)
        await page.goto(url)
        await page.wait_for_selector("#cfg:not(:empty)")
        await page.wait_for_timeout(600)

        hand = Hand(page, width * 0.55, height * 0.6)
        await page.mouse.move(hand.x, hand.y)
        rec = Recorder(page, interval)
        rec.start()
        await asyncio.sleep(1.0)

        # Glance at the header, then click into the goal box and type.
        await hand.point_at("header h1")
        await asyncio.sleep(0.5)
        await hand.click("#goal")
        await asyncio.sleep(0.4)
        await type_like_a_person(page, goal, typo_at=random.randrange(40, len(goal) // 2))
        await asyncio.sleep(0.6)

        # Press Run, then move out of the way of the plan.
        await hand.click("#go")
        await asyncio.sleep(0.3)
        await hand.move_to(width * 0.4, height * 0.62)

        # Approve each gated step (for example a file save) as it comes up, and answer each
        # question from an agent with `answer` (empty = skip), until the run ends.
        done = "document.querySelector('#status').textContent.includes('tokens')"
        while True:
            await watch_until(hand, f"!!document.querySelector('#modal.show') || {done}")
            if await page.evaluate(done):
                break
            await asyncio.sleep(0.4)
            await hand.point_at("#m-req")  # read the request first
            await asyncio.sleep(random.uniform(0.9, 1.5))
            request = await page.inner_text("#m-step") + await page.inner_text("#m-req")
            asking = await page.evaluate("document.querySelector('#modal.asking') !== null")
            if asking and answer:
                await hand.click("#m-answer")
                await asyncio.sleep(0.3)
                await type_like_a_person(page, answer, typo_at=None)
                await asyncio.sleep(0.5)
                await hand.click("#m-ok")
            elif asking:
                await hand.click("#m-deny")  # "Skip"
            else:
                await hand.click("#m-ok")
            # Queued approvals show up in the same dialog straight away, so wait until it
            # closes or shows a different request.
            await page.wait_for_function(
                """(previous) => !document.querySelector('#modal.show') ||
                    document.querySelector('#m-step').innerText
                    + document.querySelector('#m-req').innerText !== previous""",
                arg=request,
            )
            await asyncio.sleep(0.3)
            if not await page.evaluate("!!document.querySelector('#modal.show')"):
                await hand.move_to(width * random.uniform(0.3, 0.5), height * 0.7)

        # Scroll down to the timeline, look at it, then on to the answer and read through it.
        await asyncio.sleep(1.2)
        await hand.move_to(width * 0.35, height * 0.65)
        for panel in ("Timeline", "Final answer"):
            top = await page.evaluate(
                """(title) => [...document.querySelectorAll('h2')]
                    .find(h => h.textContent.startsWith(title))
                    .getBoundingClientRect().top""",
                panel,
            )
            await hand.scroll(max(0.0, top - 70))
            await asyncio.sleep(2.2 if panel == "Timeline" else 0.8)
        for _ in range(3):
            await hand.move_to(hand.x + random.uniform(60, 160), hand.y + random.uniform(15, 35),
                               speed=0.8)
            await asyncio.sleep(random.uniform(0.5, 0.9))
        await asyncio.sleep(2.0)

        await rec.stop()
        await browser.close()

    write_gif(rec.frames, out, max_width=width)


def write_gif(frames: list[tuple[bytes, float]], out: str, max_width: int) -> None:
    images: list[Image.Image] = []
    durations: list[int] = []
    previous: bytes | None = None
    for i, (shot, ts) in enumerate(frames):
        end = frames[i + 1][1] if i + 1 < len(frames) else ts + 2.5
        ms = int((end - ts) * 1000)
        if shot == previous and durations:
            durations[-1] += ms  # merge unchanged frames
            continue
        previous = shot
        img = Image.open(io.BytesIO(shot)).convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, round(img.height * max_width / img.width)))
        images.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        durations.append(ms)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)
    print(f"wrote {out}: {len(images)} frames, {sum(durations) / 1000:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default="docs/demo.gif")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    parser.add_argument("--interval", type=float, default=0.07, help="seconds between frames")
    parser.add_argument("--goal", default=GOAL)
    parser.add_argument("--answer", default="", help="typed when an agent asks a question")
    args = parser.parse_args()
    asyncio.run(record(args.url, args.out, args.width, args.height, args.interval, args.goal,
                       args.answer))


if __name__ == "__main__":
    main()
