"""The drawn parts of single screens: the horizon, the account over time, one trade's price."""

from __future__ import annotations

from rich.text import Text

from ontivum import art, plain
from ontivum.art import BLUE, DIM, LABEL, NORMAL, RULE, WHITE
from ontivum.parts import Drawn, sides
from ontivum.wordmark import MARK, NAME, NAME_BIG


class Sky(Drawn):
    """The horizon and the name, or the logo alone where the name is too wide."""

    shown = 0.0

    def on_mount(self) -> None:
        if self.app.animation_level == "none":
            self.shown = 1.0
        else:
            self.timer = self.set_interval(1 / 25, self.light)

    def light(self) -> None:
        self.shown += 0.05
        if self.shown >= 1:
            self.shown = 1.0
            self.timer.stop()
        self.refresh()

    def draw(self, width: int, height: int) -> Text:
        c = art.Canvas(width, height)
        big = width >= 84 and height >= 12
        mark = art.picture(NAME_BIG if big else NAME if width >= 60 else MARK)
        wide = len(mark[0])
        top = max(0, height - len(mark) - (4 if height >= 15 else 3))
        for bend in (art.ARC, art.FLAT):
            peak = top - 2 - art.fall(width, wide / 2, bend)  # one free row above the name's ends
            if peak >= 2:
                art.arcs(c, peak, 1 - (1 - self.shown) ** 3, bend)
                break
        if height >= len(mark):
            c.paste((width - wide) // 2, top, mark)
        c.middle(top + len(mark) + 1, "Is this stock idea real, or just luck?")
        return c.text()


class Horizon(Drawn):
    """The arcs of the home screen over the title of the warning."""

    def draw(self, width: int, height: int) -> Text:
        c = art.Canvas(width, height)
        big = width >= 100 and height >= 5
        if big and height >= 15:
            art.arcs(c, 4)
        for i, row in enumerate(art.EXPERIMENT if big else ()):
            c.middle(height - 5 + i, row, WHITE)
        if not big:
            c.write(max(0, (width - 72) // 2), height - 1, plain.WARNING[0], WHITE)
        return c.text()


class Growth(Drawn):
    """The account over time against holding the benchmark."""

    deck: dict | None = None

    def draw(self, width: int, height: int) -> Text:
        if not self.deck or height < 5:
            return Text()
        test, curve = self.deck["test"], self.deck["curve"]
        mine, index, days = curve["account_usd"], curve["benchmark_usd"], curve["days"]
        c = art.Canvas(width, height)
        title = f"${test['start_usd']:,.0f} from {days[0][:4]} to {days[-1][:4]}"
        key = "just holding the market" if index else ""
        if len(title) < width - len(key) - 21:  # a narrow window has no room for it
            c.write(0, 0, title, WHITE)
        if index:
            c.write(width - len(key) - 6, 0, "⠒ ⠒", LABEL)
            c.write(width - len(key) - 2, 0, key, NORMAL)
        c.write(width - len(key) - 20, 0, "⠒⠒", BLUE)
        c.write(width - len(key) - 17, 0, "this idea", NORMAL)
        both = mine + (index or [])
        low, high = min(both), max(both)
        plot = art.Canvas(width - 9, height - 3)
        for m in art.marks(low, high):
            y = art.level(plot, m, low, high, RULE)
            c.write(0, y + 2, f"${m:,.0f}".rjust(7), LABEL)
        if index:
            art.line(plot, index, low, high, LABEL, broken=True)
        art.line(plot, mine, low, high, BLUE)
        c.paste(9, 2, plot.cells)
        free = 0
        for i, d in enumerate(days):
            x = 9 + round(i * (plot.width - 1) / max(1, len(days) - 1))
            if i and d[:4] != days[i - 1][:4] and x >= free and x + 4 <= width:
                c.write(x, height - 1, d[:4], LABEL)
                free = x + 6
        return c.text()


class Side(Drawn):
    """The left pane of the trades: agents, ideas and each stock's wins and losses."""

    deck: dict | None = None

    def draw(self, width: int, height: int) -> Text:
        if not self.deck:
            return Text()
        ideas, rows = self.deck["board"], [Text("Agents", WHITE), Text("")]
        latest = {x["agent"]: x for x in reversed(ideas)}
        for who, x in list(latest.items())[:4]:
            rows += [Text.assemble(("○ ", LABEL), (who, WHITE)),
                     Text(f"  proposed {plain.name(x['idea'])}", LABEL)]  # fmt: skip
        if not latest:
            rows += [Text("None have run yet. Type team", LABEL),
                     Text("and they look for ideas.", LABEL)]  # fmt: skip
        rows += [Text(""), Text("Ideas", WHITE), Text("")]
        seen = {}
        for x in ideas:
            seen.setdefault(x["idea"], plain.VERDICTS[x["verdict"]] if x["verdict"]
                            else plain.STATES[x["state"]])  # fmt: skip
        for r in self.deck["tests"]:
            seen.setdefault(r["idea"], plain.VERDICTS[r["verdict"]])
        for idea, state in list(seen.items())[:5]:
            rows.append(sides(Text(plain.name(idea), NORMAL), Text(state, LABEL), width))
        rows += [Text("─" * width, RULE), Text("By stock", WHITE),
                 sides(Text(" " * 6 + "losses", LABEL), Text("wins", LABEL), width)]  # fmt: skip
        short = len(self.deck["by_stock"]) - (height - len(rows))
        for i in [i for i, r in enumerate(rows) if not r.plain][::-1][: max(0, short)]:
            del rows[i]  # a free line is worth less than a stock
        rows += self.stocks(width, height - len(rows))
        return Text("\n").join(rows[:height])

    def stocks(self, width: int, height: int) -> list[Text]:
        every = self.deck["by_stock"]
        rows = every[: height - 1] if len(every) > height > 0 else every[: max(0, height)]
        most = max((max(s["wins"], s["losses"]) for s in rows), default=1)
        half = (width - 16) // 2
        scale = min(1.0, 2 * half / max(1, most))  # half a cell is one trade, if they all fit
        out = []
        for s in rows:
            lost, won = (round(s[k] * scale) or int(s[k] > 0) for k in ("losses", "wins"))
            left, right = "▐" * (lost % 2) + "█" * (lost // 2), "█" * (won // 2) + "▌" * (won % 2)
            out.append(Text.assemble(
                (f"{s['stock'][:6]:6}", NORMAL), (f"{s['losses']:4} ", plain.LOSS),
                (f"{left:>{half}}", plain.LOSS), ("│", DIM), (f"{right:{half}}", plain.WIN),
                (f"{s['wins']:4}", plain.WIN), no_wrap=True))  # fmt: skip
        if more := len(every) - len(rows):
            out.append(Text(f"{more} more in a higher window", LABEL))
        return out


class Prices(Drawn):
    """The price before, during and after one trade."""

    trade: dict | None = None
    prices: dict | None = None

    def draw(self, width: int, height: int) -> Text:
        if not self.trade:
            return Text()
        t, p = self.trade, self.prices
        won = {"win": "made", "loss": "lost", "even": "came out even"}[t["result"]]
        much = "" if t["result"] == "even" else f" {abs(t['return']):.1%}"
        why = {"time": "when its time was up", "stop": "and hit its stop",
               "delisted": "when it was delisted"}[t["why_sold"]]  # fmt: skip
        c = art.Canvas(width, height)
        c.write(0, 0, f"{t['stock']} {won}{much} {why}", WHITE)
        when = f"Bought {plain.day(t['bought']).strip()}, sold {plain.day(t['sold']).strip()}"
        c.write(0, 1, when, LABEL)
        if not p or height < 8:
            return c.text()
        close, a, b = p["close"], p["bought"], p["sold"]
        stop = t["buy_price"] * (1 - t["settings"]["stop_pct"])
        every = [x for x in close if x == x] + [t["buy_price"], stop]
        low, high = min(every), max(every)
        plot = art.Canvas(width - 26, height - 5)
        for m in art.marks(low, high):
            y = round((plot.height * 4 - 1) * (1 - (m - low) / max(high - low, 1e-9))) // 4
            c.write(0, y + 3, f"{m:,.6g}".rjust(8), LABEL)
        for value, colour, label in ((t["buy_price"], LABEL, "bought"), (stop, plain.LOSS, "stop")):
            y = art.level(plot, value, low, high, colour)
            c.write(width - 16, y + 3, f"{label:7}{value:9,.2f}", colour)
        shade = [BLUE if a <= i <= b else LABEL for i in range(len(close))]
        shade = [x if x == BLUE else DIM for x in shade]
        filled = [close[0]]
        for x in close[1:]:
            filled.append(x if x == x else filled[-1])
        art.line(plot, filled, low, high, shade)
        c.paste(9, 3, plot.cells)
        at = [9 + round(i * (plot.width - 1) / max(1, len(close) - 1)) for i in range(len(close))]
        for i, mark in ((a, "bought"), (b, "sold")):
            c.write(min(at[i], width - 24), height - 2, "▲", WHITE)
            if mark == "sold" or at[b] - at[a] > 8:
                c.write(min(at[i] + 2, width - 22), height - 2, mark, LABEL)
        free = 0
        for i, d in enumerate(p["days"]):
            if i and d[5:7] != p["days"][i - 1][5:7] and at[i] >= free:
                c.write(at[i], height - 1, plain.day(d)[3:6], LABEL)
                free = at[i] + 5
        return c.text()


class Strip(Drawn):
    """Every trade of the test in order: high is a win, low is a loss."""

    trades: list[dict] = []

    def draw(self, width: int, height: int) -> Text:
        rows = [Text(f"Wins and losses, all {len(self.trades)}", WHITE), Text("")]
        room = max(0, height - 4) * width
        line = Text()
        for t in self.trades[:room][::-1]:
            line.append(*{"win": ("▀", plain.WIN), "loss": ("▄", plain.LOSS)}.get(
                t["result"], ("·", LABEL)))  # fmt: skip
        rows += [line[i : i + width] for i in range(0, len(line), width)]
        rows += [Text(""), Text("High is a win, low is a loss.", LABEL)]
        return Text("\n").join(rows)
