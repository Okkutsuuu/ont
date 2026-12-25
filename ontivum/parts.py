"""What every screen is made of: the header, the box with its menu, the line of keys, questions."""

from __future__ import annotations

import re

from rich.text import Text
from textual import events, on
from textual.actions import SkipAction
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.coordinate import Coordinate
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import DataTable, Static, TextArea

from ontivum import art, commands, plain
from ontivum.art import BLUE, LABEL, NORMAL, WHITE
from ontivum.wordmark import MARK

SHORT_NOTICE = "Simulated. Not financial advice, at your own risk."
SHORTEST_NOTICE = "Not financial advice, at your own risk."
TINY_NOTICE = "Not financial advice. Your risk."
WIDE = 120  # columns from which both panes fit
MENU_ROWS = 8  # and more in a high window
SHORTCUTS = (
    ("/", "every command"), ("@prices", "write to one agent"), ("tab", "finishes a command"),
    ("esc", "stops, or goes back"), ("ctrl+c", "stops; twice leaves"),
    ("up, down", "what you typed before"), ("ctrl+r", "search what you typed"),
    ("ctrl+j", "a new line"), ("page down", "reads on"), ("help", "the whole list"),
)  # fmt: skip


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{s:02}" if m >= 60 else f"{m}:{s:02}"


def took(seconds: float) -> str:
    s = int(seconds)
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60} s"


def sides(left: Text, right: Text, width: int) -> Text:
    """One line with something at each end."""
    gap = max(1 if left and right else 0, width - left.cell_len - right.cell_len)
    return Text.assemble(left, " " * gap, right, no_wrap=True)


def clean(text: str) -> str:
    """Words from an agent are only ever text: no markup, no terminal codes."""
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text).expandtabs(4)
    return "".join(c for c in text if c.isprintable() or c == "\n")


def marked(text: Text) -> Text:
    """`words` to type stand out in white, without the marks around them."""
    for m in reversed(list(re.finditer(r"`([^`\n]+)`", text.plain))):
        text = Text.assemble(text[: m.start()], (m[1], WHITE), text[m.end() :])
    return text


def wrapped(text: str, width: int, style: str) -> list[Text]:
    out = []
    for part in clean(text).split("\n"):
        out += Text(part, style).wrap(None, max(10, width)) if part else [Text("")]
    return out


def spoken(text: str, width: int) -> list[Text]:
    """An agent's answer. It may stress **a word** or name `a command`; lists keep their indent."""
    out = []
    for part in clean(text).strip().split("\n"):
        lead, mark, words = re.fullmatch(r"(\s*)([-*•] |\d+[.)] |#+ )?(.*)", part).groups()
        mark = "" if mark is None or mark[0] == "#" else "• " if mark[0] in "-*•" else mark
        line = Text()
        for i, piece in enumerate(re.split(r"\*\*(.+?)\*\*|`([^`]+)`", words)):
            if piece:
                line.append(piece, NORMAL if i % 3 == 0 else WHITE)
        inset = len(lead) + len(mark)
        rows = line.wrap(None, max(10, width - inset)) if words else [Text("")]
        out += [Text(f"{lead}{mark}" if i == 0 else " " * inset, NORMAL) + row
                for i, row in enumerate(rows)]  # fmt: skip
    return out


# --- drawn parts ---------------------------------------------------------------------------------


class Drawn(Widget):
    """A widget that is drawn again for its size by `draw(width, height)`."""

    def draw(self, width: int, height: int) -> Text:
        raise NotImplementedError

    def render(self) -> Text:
        w, h = self.content_size
        return self.draw(w, h) if w > 0 and h > 0 else Text()


class Head(Drawn):
    """The logo, what this screen shows, a few numbers, and the blue to red line."""

    title = about = more = ""
    numbers: tuple[tuple[str, str, str], ...] = ()

    def say(self, title: str, about: str = "", more: str = "",
            numbers: tuple[tuple[str, str, str], ...] = ()) -> None:  # fmt: skip
        self.title, self.about, self.more, self.numbers = title, about, more, numbers
        self.refresh()

    def draw(self, width: int, height: int) -> Text:
        c = art.Canvas(width, height)
        x = y = 0
        if height >= 6:
            c.paste(0, 0, art.picture(MARK))
            x, y = 13, 1
        c.write(x, y, self.title, WHITE)
        about, more = self.about, self.more
        if height < 6 and more and len(about) + len(more) + 2 <= width // 2:
            about = f"{about}, {more}" if about else more
        if height > 2:
            c.write(x, y + 1, about, LABEL)
        if height > 5:
            c.write(x, y + 2, more, LABEL)
        at, room = width, x + max(len(self.title), len(about) if height > 2 else 0) + 2

        def wide(label: str, value: str, *_) -> int:
            return 3 + (max(len(label), len(value)) if height > 2 else len(label) + 1 + len(value))

        shown = list(self.numbers)
        for name in ("Win rate", "Account", "Open so far", "Open", "Losses", "Wins", "Round"):
            if width - sum(wide(*n) for n in shown) >= room:
                break
            shown = [n for n in shown if n[0] != name]
        for label, value, style in reversed(shown):
            at -= wide(label, value)
            if at < room:
                break
            c.write(at + 3, y, label, LABEL)
            c.write(*((at + 3, y + 1) if height > 2 else (at + 4 + len(label), y)), value, style)
        for i in range(width):
            c.write(i, height - 1, "─", art.spectrum(i / max(1, width - 1)))
        return c.text()


class Foot(Drawn):
    """The keys of this screen, the way back first, and the notice, which is on every screen."""

    def __init__(self, *keys: tuple[str, str], short: bool = True):
        super().__init__()
        self.keys, self.short = keys, short
        self.lent: tuple[tuple[str, str], ...] = ()  # the keys of a list that is open over the box

    def lend(self, keys: tuple[tuple[str, str], ...]) -> None:
        if keys != self.lent:
            self.lent = keys
            self.refresh()

    def say(self, *keys: tuple[str, str]) -> None:
        self.keys = keys
        self.refresh()

    def draw(self, width: int, height: int) -> Text:
        words = (SHORT_NOTICE, SHORTEST_NOTICE, TINY_NOTICE)[: 3 if width < 60 else 2]
        words = words if self.short else (plain.NOTICE, *words)
        keys = self.lent or self.keys
        for notice in words:  # the longest notice that leaves room for every key, or the last one
            left = Text(no_wrap=True)
            for key, what in keys:
                part = Text.assemble((key, WHITE), " ", (what, LABEL), "   ")
                if left.cell_len + part.cell_len - 1 + len(notice) <= width:
                    left.append_text(part)
            if left.plain.count("   ") == len(keys):
                break
        left.rstrip()
        said = Text(notice, LABEL)
        return sides(left, said, width) if self.short else sides(said, left, width)


# --- the box -------------------------------------------------------------------------------------


MENU_KEYS = (("up/down", "chooses"), ("enter", "takes it"), ("esc", "closes the list"))


class Menu(Drawn):
    """What fits the typed line: commands after a slash, or what was typed before."""

    class Picked(Message):
        pass

    def __init__(self):
        super().__init__()
        self.rows: list[commands.Choice] = []
        self.at = self.first = 0

    @property
    def most(self) -> int:
        high = self.app.size.height
        return max(6, high // 2 if high > 40 or hasattr(self.screen, "make_room") else high // 3)

    def show(self, rows: list[commands.Choice]) -> None:
        if rows != self.rows:
            self.at = self.first = 0
        self.rows = rows
        self.display = bool(rows)
        self.styles.height = min(self.most, len(rows)) + (len(rows) > self.most)
        if make_room := getattr(self.screen, "make_room", None):
            make_room(self.display)
        for foot in self.screen.query(Foot):
            foot.lend(MENU_KEYS if rows else ())
        self.refresh(layout=True)

    def move(self, step: int) -> None:
        self.at = (self.at + step) % len(self.rows)
        self.first = min(self.at, max(self.first, self.at - self.most + 1))
        self.refresh()

    def page(self, step: int) -> None:
        last = len(self.rows) - 1
        self.move(min(last, max(0, self.at + step * (self.most - 1))) - self.at)

    @property
    def row(self) -> commands.Choice | None:
        return self.rows[self.at] if self.rows else None

    def draw(self, width: int, height: int) -> Text:
        more = len(self.rows) > height or len(self.rows) > self.most
        height -= more
        if self.at >= self.first + height:  # fewer rows fit than asked for
            self.first = self.at - height + 1
        wide = min(max(len(r.shown) for r in self.rows) + 3, width) if self.rows else 0
        lines = []
        for i, r in enumerate(self.rows[self.first : self.first + height], self.first):
            on_it = i == self.at
            line = Text.assemble(("› " if on_it else "  ", BLUE),
                                 (r.shown.ljust(wide), WHITE if on_it else NORMAL),
                                 (r.what, WHITE if on_it else LABEL), no_wrap=True)  # fmt: skip
            line.truncate(width, overflow="ellipsis")
            lines.append(line)
        if more:
            below = len(self.rows) - self.first - height
            lines.append(Text(f"    {below} more below" if below else "    that is all of them",
                              LABEL))  # fmt: skip
        return Text("\n").join(lines)

    def on_click(self, event: events.Click) -> None:
        if self.first + event.y < len(self.rows):
            self.at = self.first + event.y
            self.post_message(self.Picked())


class Rows(DataTable):
    """A table whose chosen row has a mark, so that it does not take colour to see it."""

    def __init__(self):
        super().__init__(cursor_type="row", cell_padding=0, cursor_foreground_priority="renderable")

    def fill(self, columns: list[tuple[str | Text, int]], rows: list[list], at: int) -> None:
        """columns: (its title, its width)."""
        self.clear(columns=True)
        self.add_column("", width=2)
        for title, width in columns:
            self.add_column(title, width=width)
        for cells in rows:
            self.add_row(Text(""), *cells)
        self.move_cursor(row=at, animate=False)
        self.mark(self.cursor_row, "›")

    def mark(self, row: int, sign: str) -> None:
        if self.is_valid_row_index(row) and self.columns:
            self.update_cell_at(Coordinate(row, 0), Text(sign, BLUE))

    def watch_cursor_coordinate(self, old: Coordinate, new: Coordinate) -> None:
        super().watch_cursor_coordinate(old, new)
        if old.row != new.row:
            self.mark(old.row, "")
            self.mark(new.row, "›")


class Line(TextArea):
    """The text field. It always has the keyboard; keys that mean nothing in an empty field move
    the screen behind it. It grows with what is typed, and keeps the lines of what is pasted."""

    BINDINGS = [Binding("tab", "tab(1)", show=False), Binding("shift+tab", "tab(-1)", show=False),
                Binding("escape", "clear", show=False),
                Binding("ctrl+r", "search", show=False),
                Binding("ctrl+y", "put_back", show=False),
                Binding("ctrl+underscore", "undo", show=False),
                Binding("ctrl+d", "end_or_delete", show=False)]  # fmt: skip
    MOST = 6  # lines it shows at once

    def __init__(self, hint: str):
        super().__init__("", placeholder=hint, highlight_cursor_line=False)
        self.cut = ""  # what ctrl+u, ctrl+k or ctrl+w took away last

    @property
    def box(self) -> Box:
        return next(x for x in self.ancestors if isinstance(x, Box))

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.load_text(text)
        self.move_cursor(self.document.end)

    def fit(self) -> None:
        self.styles.height = min(self.MOST, max(1, self.wrapped_document.height))

    def on_resize(self) -> None:
        self.fit()

    async def _on_key(self, event: events.Key) -> None:
        if not self.box.stays or event.key in ("enter", "escape", "ctrl+u"):
            self.box.say("")
        shortcuts = self.box.shortcuts(False)
        if event.key == "escape" and shortcuts:  # it closes only them
            event.stop()
            event.prevent_default()
        elif event.key == "enter":
            event.stop()
            event.prevent_default()
            if self.text.endswith("\\") and self.cursor_at_end_of_text:
                self.action_delete_left()
                self.insert("\n")
            else:
                self.box.enter()
        elif event.key in ("ctrl+j", "shift+enter", "alt+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
        elif event.character == "?" and not self.text and isinstance(self.screen, Page):
            event.stop()
            event.prevent_default()
            self.box.shortcuts(not shortcuts)
        else:
            await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        event.stop()
        event.prevent_default()
        self.box.say("")
        text = event.text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).rstrip("\n")
        text = "".join(c for c in text if c.isprintable() or c == "\n")
        self.insert(text.strip() if "\n" not in text else text)
        if (lines := text.count("\n") + 1) > self.MOST:
            self.box.say(f"{lines} lines pasted. All of them are sent, also those that don't show.")

    def _behind(self, action: str, *args) -> bool:
        """Let the screen do something with a key that an empty field has no use for."""
        do = getattr(self.screen, action, None)
        if self.text or do is None:
            return False
        return do(*args) is not False

    def _up_or_down(self, step: int, edge: bool, move) -> None:
        if self.box.menu.rows:
            self.box.menu.move(step)
        elif not self._behind("go_rows", step):
            self.app.recall(self, step) if edge else move()

    def action_cursor_up(self, select: bool = False) -> None:
        edge = self.navigator.is_first_wrapped_line(self.cursor_location)
        self._up_or_down(-1, edge, lambda: super(Line, self).action_cursor_up(select))

    def action_cursor_down(self, select: bool = False) -> None:
        edge = self.navigator.is_last_wrapped_line(self.cursor_location)
        self._up_or_down(1, edge, lambda: super(Line, self).action_cursor_down(select))

    def action_cursor_page_up(self) -> None:
        self._page(-1)

    def action_cursor_page_down(self) -> None:
        self._page(1)

    def _page(self, step: int) -> None:
        if self.box.menu.rows:
            self.box.menu.page(step)
        elif move := getattr(self.screen, "go_page", None):
            move(step)

    def action_tab(self, step: int) -> None:
        if not self.box.complete():
            self._behind("go_tab", step)

    def action_cursor_left(self, select: bool = False) -> None:
        if not self._behind("go_side", -1):
            super().action_cursor_left(select)

    def action_cursor_right(self, select: bool = False) -> None:
        if not self._behind("go_side", 1):
            super().action_cursor_right(select)

    def action_cursor_line_start(self, select: bool = False) -> None:
        if not self._behind("go_end", -1):
            super().action_cursor_line_start(select)

    def action_cursor_line_end(self, select: bool = False) -> None:
        if not self._behind("go_end", 1):
            super().action_cursor_line_end(select)

    def action_clear(self) -> None:
        if self.box.searching:
            self.box.clear()
        elif self.text == "/":
            self.value = ""
        elif self.box.menu.rows:
            self.box.close()
        elif self.text and not getattr(self.screen, "answering", False):
            self.box.clear()
        else:
            raise SkipAction  # the screen stops an answer, or goes back; a draft stays

    def taking(self, action) -> None:
        """Delete something, and keep it for ctrl+y."""
        before = self.text
        action()
        at = self.document.get_index_from_location(self.cursor_location)
        if gone := before[at : at + len(before) - len(self.text)]:
            self.cut = gone

    def action_delete_word_left(self) -> None:
        self.taking(super().action_delete_word_left)

    def action_delete_to_start_of_line(self) -> None:
        self.taking(super().action_delete_to_start_of_line)

    def action_delete_to_end_of_line_or_delete_line(self) -> None:
        self.taking(super().action_delete_to_end_of_line_or_delete_line)

    def action_put_back(self) -> None:
        self.insert(self.cut)

    def action_search(self) -> None:
        self.box.search()

    def action_end_or_delete(self) -> None:
        if self.text:
            self.action_delete_right()
        else:
            self.app.action_stop("ctrl+d")


class Box(Vertical):
    """One box where anything can be typed, with the menu over it and a word of help."""

    class Typed(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def __init__(self, hint: str = "Ask anything, or type / for commands", under: bool = False,
                 bare: bool = False):  # fmt: skip
        super().__init__()
        self.hint, self.under, self.bare = hint, under, bare
        self.searching = False
        self.draft = ""  # what was in the box before the search
        self.meant = ""  # a line that tab puts in the box
        self.said = ""  # the word of help that shows now
        self.stays = False  # it goes with the line that is begun, not with the next key

    def compose(self) -> ComposeResult:
        note = Static("", id="note")
        news = Static("", id="elsewhere")
        keys_ = Static("", id="shortcuts")
        menu = Menu()
        note.display = news.display = menu.display = keys_.display = False
        if not self.under:
            yield news
            yield menu
            yield keys_
            yield note
        with Horizontal(id="field"):
            yield Static(">", id="prompt")
            yield Line(self.hint)
            yield Static("", id="aside")
        if self.under:
            yield note
            yield keys_
            yield menu

    @property
    def menu(self) -> Menu:
        return self.query_one(Menu)

    @property
    def line(self) -> Line:
        return self.query_one(Line)

    def on_resize(self) -> None:
        self.set_class(self.size.width < 62, "tight")

    def aside(self, text: str) -> None:
        self.query_one("#aside", Static).update(Text(text, LABEL))

    def say(self, text: str, style: str = LABEL, stays: bool = False) -> None:
        """A word next to the box. It goes away with the next key, or stays until enter."""
        note, self.said, self.stays = self.query_one("#note", Static), text, stays
        if text or note.display:
            note.update(marked(Text(text, style)))
            note.display = bool(text)

    def tell(self, news: Text | None) -> None:
        """The line over the box about what goes on somewhere else. It stays."""
        for part in self.query("#elsewhere"):
            if news is not None or part.display:
                part.update(news or "")
                part.display = news is not None

    def put(self, text: str, over: bool = False) -> None:
        """Give the person their line back, or start one for them. over: the next letter takes its
        place, while an arrow or tab keeps it."""
        self.line.value = text
        if over:
            self.line.select_all()

    def clear(self) -> None:
        if self.searching:
            self.close()
            self.put(self.draft)
            return
        text, self.line.value = self.line.value, ""
        self.close()
        if not self.bare and text and self.app.remember(text):
            self.say("Cleared. The up arrow brings it back.")

    def agents(self) -> list[tuple[str, str]]:
        """Who can be written to on this screen, and what they are doing."""
        people = getattr(self.screen, "to_write_to", None)
        return people() if people else []

    def close(self) -> None:
        if self.searching:
            self.searching = False
            self.query_one("#prompt", Static).update(">")
            self.query_one("#field").remove_class("search")
            self.line.placeholder = self.before
        self.menu.show([])

    def shortcuts(self, show: bool) -> bool:
        """The keys, in columns under or over the box. Returns whether they were there."""
        part = self.query_one("#shortcuts", Static)
        before = part.display
        if before == show:
            return before
        if show:
            own = [k for foot in self.screen.query(Foot) for k in foot.keys if k[0] not in "/?"]
            taken = {k.replace("/", ", ") for k, _ in own}
            all_ = [*own, *(k for k in SHORTCUTS if k[0] not in taken)]
            across = max(1, min(3, (self.size.width - 4) // 36))
            down = -(-len(all_) // across)
            rows = [Text.assemble(*(x for key, what in all_[i::down] for x in
                                    ((f"{key:12}", WHITE), (f"{what:24}", LABEL))), no_wrap=True)
                    for i in range(down)]  # fmt: skip
            part.update(Text("\n").join(rows))
        part.display = show
        if make_room := getattr(self.screen, "make_room", None):
            make_room(show)
        return before

    def search(self) -> None:
        """What was typed before, newest first; letters narrow it down. The line that was begun
        comes back with esc."""
        if not self.bare and not self.searching:
            self.draft, self.searching = self.line.value, True
            self.query_one("#prompt", Static).update("search")
            self.query_one("#field").add_class("search")
            self.before, self.line.placeholder = self.line.placeholder, "a word of what you typed"
            self.line.value = ""
            self.fill("")

    def fill(self, text: str) -> None:
        if self.searching:
            old = dict.fromkeys(t for t in reversed(self.app.history) if text.lower() in t.lower())
            self.menu.show([commands.Choice(t, " ".join(t.split()), "", False) for t in old][:50])
            if not self.menu.rows:
                self.say("Nothing you typed before has that in it. esc ends the search.")
        elif text.startswith("@") and " " not in text and (who := self.agents()):
            self.menu.show([commands.Choice(f"@{n}", f"@{n}", what, False) for n, what in who
                            if n.startswith(text[1:].lower())])  # fmt: skip
        elif not self.bare:
            self.menu.show(commands.menu(text, self.app.ws))
            if text.startswith("/") and " " not in text and not self.menu.rows:
                self.say("No command begins like that.")

    @on(TextArea.Changed)
    def changed(self, event: TextArea.Changed) -> None:
        event.stop()
        self.line.fit()
        if not self.line.text or self.line.text != self.meant:
            self.fill(self.line.text)

    @on(Menu.Picked)
    def clicked(self, event: Menu.Picked) -> None:
        event.stop()
        self.enter()

    def complete(self) -> bool:
        """What tab does with a line that is begun. False when there is nothing to finish."""
        row, text = self.menu.row, self.line.value
        if self.meant:
            self.put(self.meant)
            self.meant = ""
        elif row:
            more = not self.searching and row.shown[0] == "/" and " " not in row.value
            space = more or row.shown[0] == "@"
            takes = (
                more and commands.BY_NAME[commands.OTHER.get(row.value[1:], row.value[1:])].takes
            )
            if not more:
                self.close()
            self.put(row.value + " " * (space and takes != commands.ALONE))
            if not more:
                self.menu.show([])
        elif text and " " not in text and not text.startswith("/"):
            fits = [c.name for c in commands.COMMANDS if c.name.startswith(text.lower())]
            if len(fits) == 1:
                takes = commands.BY_NAME[fits[0]].takes != commands.ALONE
                self.put(fits[0] + " " * takes)
            elif fits:
                self.put(f"/{text}")
        return bool(text or row)

    def enter(self) -> None:
        row, text = self.menu.row, self.line.value.rstrip().lstrip("\n")
        if self.searching:
            if row:
                self.close()
                self.put(row.value)
                self.menu.show([])
            return
        if row and text != row.value:
            text = row.value
            if not row.runs:
                self.put(f"{text} ")
                return
        self.meant = ""
        self.close()
        if not text or text == "/":
            self.line.value = ""
            opens = getattr(self.screen, "go_open", None)
            if opens and not text:
                opens()
            return
        self.line.value = ""
        if not self.bare and not self.app.remember(text):
            self.say("That looks like a key, so it was not sent and not kept. Type `account` for "
                     "Alpaca keys, or `key` for Twelve Data.", WHITE)  # fmt: skip
            return
        self.post_message(self.Typed(text))


# --- screens -------------------------------------------------------------------------------------


def sized(screen: Screen) -> None:
    """The classes that app.tcss uses for small windows. The size of the whole window counts: the
    screen's own size depends on its margins, and those depend on these classes."""
    width, height = screen.app.size
    screen.set_class(width < WIDE, "narrow")
    screen.set_class(width < 58, "slim")
    screen.set_class(height < 36, "short")
    screen.set_class(height < 30, "low")
    screen.set_class(height < 20, "tiny")


class Page(Screen):
    """A screen with the box at its foot. The box has the keyboard, so typing always works."""

    BINDINGS = [Binding("escape", "leave", show=False)]
    mover: str = ""  # the table that the arrows move
    reader: str = ""  # the part that page up and page down scroll

    def on_resize(self) -> None:
        sized(self)

    def on_mount(self) -> None:
        for x in self.query("DataTable, VerticalScroll"):
            x.can_focus = False  # a click there must not take the keyboard from the box
        self.query_one(Line).focus()

    def on_screen_resume(self) -> None:
        for line in self.query(Line):
            line.focus()
            self.tell()

    def tell(self) -> None:
        """Say over the box what goes on somewhere else. The app calls this every second."""
        self.box.tell(self.app.elsewhere())

    @property
    def box(self) -> Box:
        return self.query_one(Box)

    def table(self) -> DataTable | None:
        return self.query_one(self.mover, DataTable) if self.mover else None

    def go_rows(self, step: int) -> bool:
        table = self.table()
        if table is not None:
            table.action_cursor_down() if step > 0 else table.action_cursor_up()
        return table is not None

    def go_page(self, step: int) -> bool:
        table = self.table()
        if table is not None:
            table.action_page_down() if step > 0 else table.action_page_up()
        elif self.reader:
            part = self.query_one(self.reader, VerticalScroll)
            part.scroll_relative(y=step * max(1, part.size.height - 2), animate=False)
        return bool(table is not None or self.reader)

    def go_end(self, step: int) -> bool:
        table = self.table()
        if table is not None:
            table.move_cursor(row=table.row_count - 1 if step > 0 else 0)
        elif self.reader:
            part = self.query_one(self.reader, VerticalScroll)
            part.scroll_end(animate=False) if step > 0 else part.scroll_home(animate=False)
        return bool(table is not None or self.reader)

    def action_leave(self) -> None:
        self.app.action_back()


class Ask(ModalScreen[str | None]):
    """A question with a few answers. Arrows and enter pick one, and so does its number. Letters
    leave only the answers with a word that starts like that."""

    BINDINGS = [Binding("escape", "back", show=False),
                Binding("up", "move(-1)", show=False), Binding("down", "move(1)", show=False),
                Binding("tab", "move(1)", show=False), Binding("shift+tab", "move(-1)", show=False),
                Binding("enter", "pick", show=False)]  # fmt: skip

    def __init__(self, question: str, answers: list[tuple[str, ...]], about: str = "",
                 again: str | None = None, still=None, at: int = 0):  # fmt: skip
        """answers: (what is returned, the words, an explanation if it needs one).
        again: what ctrl+c answers when this came up because of ctrl+c.
        still: the question goes away once this says that it has no point any more.
        at: the answer that is marked first."""
        super().__init__()
        self.question, self.every, self.about = question, answers, about
        self.again, self.at, self.still, self.typed = again, at, still, ""

    @property
    def answers(self) -> list[tuple[str, ...]]:
        words, starts = self.typed.lower().split(), re.compile(r"[\W_]+")
        return [
            a
            for a in self.every
            if all(
                any(
                    x.startswith(w)
                    for x in [
                        *starts.split(" ".join(a[1:]).lower()),
                        *" ".join(a[1:]).lower().split(),
                    ]
                )
                for w in words
            )
        ]

    def compose(self) -> ComposeResult:
        with Vertical(id="ask", classes="roomy" if any(len(a) > 2 for a in self.every) else ""):
            yield Static(Text(self.question, WHITE))
            if self.about:
                yield Static(Text(self.about, LABEL))
            with VerticalScroll(id="answers", can_focus=False):
                yield Static(id="rows")
            yield Static(id="keys")

    def on_mount(self) -> None:
        self.draw()
        if self.still:
            self.set_interval(0.5, self.look)

    def look(self) -> None:
        """Close when there is no point in asking any more. A timer waits for what its function
        returns, and a screen can't wait for its own end: so this returns nothing."""
        if self.is_current and not self.still():
            self.dismiss(None)

    def on_resize(self) -> None:
        sized(self)
        self.call_after_refresh(self.draw)
        self.call_after_refresh(self.show_it)

    def draw(self) -> None:
        width = self.query_one("#rows").size.width or 60
        wide = max(len(a[1]) for a in self.every) + 3
        two = any(len(a) > 2 for a in self.every) and width < wide + 40
        lines, self.tops = [], []
        self.query_one("#keys", Static).update(Text.assemble(
            ("enter", WHITE), " picks   ", ("esc", WHITE), " goes back",
            *(("   ", (self.typed, WHITE), "\u2588") if self.typed else
              ("   letters search",) if self.long else ()),
            style=LABEL, no_wrap=True, overflow="ellipsis"))  # fmt: skip
        if not self.answers:
            other = commands.read(self.typed.split()).name
            lines.append(Text(f"  Enter leaves this question and runs {self.typed}." if other else
                              "  Nothing here has that in it.", LABEL))  # fmt: skip
        for i, (_, words, *more) in enumerate(self.answers):
            on_it = i == self.at
            line = Text.assemble(("› " if on_it else "  ", BLUE), (f"{i + 1}. ", LABEL),
                                 (words if two else words.ljust(wide) if more else words,
                                  WHITE if on_it else NORMAL), no_wrap=True)  # fmt: skip
            self.tops.append(len(lines))
            inset = 5 if two else line.cell_len
            rest = wrapped(more[0], width - inset, NORMAL if on_it else LABEL) if more else []
            if rest and not two:
                line.append_text(rest.pop(0))
            line.truncate(width, overflow="ellipsis")
            lines += [line, *(Text(" " * inset) + x for x in rest)]
        self.tops.append(len(lines))
        self.query_one("#rows", Static).update(Text("\n").join(lines))

    @property
    def long(self) -> bool:
        return len(self.every) > 3

    def action_back(self) -> None:
        if self.typed:
            self.narrow("")
        else:
            self.dismiss(None)

    def narrow(self, typed: str) -> None:
        self.typed, self.at = typed, 0
        self.draw()

    def action_move(self, step: int) -> None:
        if not self.answers:
            return
        self.at = (self.at + step) % len(self.answers)
        self.draw()
        self.show_it()

    def show_it(self) -> None:
        """Scroll until the whole answer that is marked shows."""
        part, top, end = self.query_one("#answers"), self.tops[self.at], self.tops[self.at + 1]
        if top < part.scroll_y:
            part.scroll_to(y=top, animate=False)
        elif end > part.scroll_y + part.size.height:
            part.scroll_to(y=min(top, end - part.size.height), animate=False)

    def action_pick(self) -> None:
        if self.answers:
            self.dismiss(self.answers[self.at][0])
        elif commands.read(self.typed.split()).name:  # a command instead of an answer
            self.dismiss(None)
            self.app.call_after_refresh(self.app.do, self.typed)

    def on_key(self, event: events.Key) -> None:
        if event.key.isdigit() and not self.typed and 1 <= int(event.key) <= len(self.answers):
            event.stop()
            self.dismiss(self.answers[int(event.key) - 1][0])
        elif event.key == "backspace":
            event.stop()
            self.narrow(self.typed[:-1])
        elif event.is_printable and event.character and not (
                event.character == " " and not self.typed):  # fmt: skip
            event.stop()
            self.narrow(self.typed + event.character)

    def on_click(self, event: events.Click) -> None:
        rows = self.query_one("#rows")
        if rows.region.contains(event.screen_x, event.screen_y):
            y = event.screen_y - rows.region.y
            at = max((i for i, top in enumerate(self.tops[:-1]) if top <= y), default=None)
            if at is not None:
                self.dismiss(self.answers[at][0])
