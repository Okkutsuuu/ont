# ont

Is this stock idea real, or just luck? `ont` is a command, and a set of tools for an AI agent (Claude,
ChatGPT or any other MCP client), to test stock ideas on public data the way a quant would: real
costs, risk limits, a benchmark, and parameters judged only on years they were not chosen on.

**This is not financial advice.** Nobody here is a financial advisor and nothing here recommends
buying or selling anything. Results are simulated and past results do not predict future ones. You
can lose money. Any decision is yours and at your own risk.

The tests never place an order. Apart from them, an agent can prepare trades with **pretend money**
on Alpaca's paper account, and only your own yes places one. Real money cannot be reached from here.
See [Paper trades](#paper-trades).

## Install

Most ideas turn out to be luck, and ont says so. It is an experiment and not financial advice.

```sh
curl --proto '=https' -fsSL https://raw.githubusercontent.com/okkutsuuu/ont/main/install.sh | sh
ont                      # from any folder; ontivum is the long name
ont demo                 # made-up prices and two tested ideas, no account or key needed
ont update               # when you want the newest version
```

It runs on a Mac or on Linux and needs no password. It uses [uv](https://docs.astral.sh/uv), and gets
it first if you don't have it. Questions and the team need Claude Code, Codex or Grok, signed in with
your own account. `uv tool uninstall ont` takes ont off again and leaves your data in `~/.ontivum`.
It is not on PyPI: `pip install ont` gets you someone else's program.

ont never updates itself unless you ask for it: `ont update --auto on` gets the newest version the first
time you open it on a day, and `--auto off` stops that.

To change the code yourself, clone this repo and run `sh scripts/install.sh` in it. `uv sync` and
`uv run streamlit run dashboard/app.py` open a read-only page with your tests in the browser; start
it with `ONT_HOME=~/.ontivum` so that it finds them.

## What you can type

It opens full screen with one box. Type a question in plain words, or a command. `/` lists them all
and `?` shows the keys:

| Type | What happens |
|---|---|
| `what looks good right now?` | The assistant looks and says what it found. Go on talking as you like |
| `test breakout hold_days=10,20,40` | Tries an idea on past prices |
| `trades` | Every win and loss of the newest test. Enter opens one trade |
| `tests` | Everything you tested. Tab sorts it, enter opens one |
| `team`, then `@prices skip the banks` | Agents look for ideas, and you can write to them while they work |
| `buy 5 AAPL and sell at 20% profit`, `sell AAPL` | Writes down a paper trade, and you say yes or no |
| `paper` | Your [paper trades](#paper-trades): pretend money, real prices, wins and losses |
| `show me tesla`, or `history TSLA` | What a stock did, one line a year |
| `agents`, or `model`, `effort`, `usage` | Pick who answers. See whose plan pays, what is left and what was used |
| `resume` | An earlier conversation goes on |
| `account`, `key` | Connects a paper account, or a key for prices |
| `demo`, `ideas`, `screen`, `stocks`, `blind` | Made-up prices to start with, and the rest |
| `help test` | What a command takes, with examples to pick from |

A command with a typing mistake comes back corrected, and enter runs it. esc stops what is going on,
or goes back.

The same commands print in a normal terminal, `--json` gives the data to another program, and
the rest of the tools work from there too:

```sh
ont trades breakout --losses
ont trades --json | jq .totals
ont ask "is insider buying worth a look?"
ont tell @prices how is it going?
ont use claude opus high     # who answers from now on; `ont use any` undoes it
ont -c                       # goes on with the last conversation; ont -r picks one
```

**Who answers.** Without a choice, the first agent that is ready answers: Claude, then Codex, then
Grok. A choice holds for questions, the team and blind tests, and is kept in `agent.json` in the data
folder. An option such as `--agent codex` goes before it for one run. You can pick only what the
agents on your computer say they have. Codex's levels `ultra` and `persistent` are left out: they
start more agents or go on without end. A higher effort raises the usual spending cap: twice for
`high`, three times for `xhigh`, five times for `max`, unless you give `--budget`.

**What it used.** Under each answer is who gave it, how long it took and the tokens it used, which
are pieces of words. Claude and Codex report them with every answer and Grok with most; where one
does not, `usage` says so. What is left of the plan comes from the agent too, and counts everything
you do with it, not only here.

**A stock's past.** `history TSLA` needs no dataset. It takes the first source that has the stock:
Twelve Data if you saved a key with `ont key` or set `TWELVEDATA_API_KEY` (up to 19 years), the
prices that come with a connected Alpaca paper account (from 2016), or real prices saved here.
Made-up prices only answer for the made-up stocks of the demo, and say so.

**Writing to agents.** They read your message after the step they are on, answer in a sentence or
two and carry on. Tab or `@` picks who gets it. ctrl+c stops one of them or all. This works
for Claude, Codex and Grok, because the message travels with the tools and not with the agent.
Agents in a blind test cannot be texted: a hint could give the answer away.

**Saying yes.** A paper trade that you or an agent wrote down comes up as a question with a box of
its own. Only the whole word `yes` typed there places it. A yes in the conversation does not, and no
agent can say it. `ont account` connects the paper account, and `ont confirm` brings a question
back.

It keeps its data in `~/.ontivum`; set `ONT_HOME` to use another folder. Every test on real prices
makes the bar higher for all later ones in the same folder.

The first start shows a warning that you accept by typing `yes`. Nothing else runs before that, in a
script either.

## Give it to your agent

**Claude Code**

```sh
claude mcp add ont -- ont serve
```

It uses the key you saved with `ont key` on a Mac. Elsewhere, set the variables of `.env.example` in
your shell's own settings file. Don't type a key into a command: your shell remembers it.

**Claude Desktop** and other clients that start local servers: use the command `ont` with the
argument `serve` in their MCP settings.

**ChatGPT** connects to a web address, not to a local command. `ont serve --http` serves
`http://127.0.0.1:8765/mcp` on this computer only, and ChatGPT reaches it through OpenAI's Secure MCP
Tunnel (see their developer mode guide). The server has no login, so do not expose it any other way.
Your paper account is left out there, because other programs on your computer can use that address.

Without MCP, every tool also runs from a shell: `ont call list_ideas`.

`--role proposer` leaves out the tools that test ideas, for an agent that should only propose.

Then ask in plain words, for example "test whether buying after insider purchases beat SPY for these
20 stocks since 2014".

| Tool | What it does |
|---|---|
| `about`, `list_ideas` | How to use it, the rules that can be tested and their limits |
| `fetch_dataset` | Daily prices, and SEC insider purchases if asked, saved with checksums |
| `import_dataset`, `demo_dataset` | Your own price file from the imports folder, or made-up prices |
| `test_idea` | Walk-forward backtest with a verdict |
| `screen_stocks` | Stocks matching an idea on the newest day, next to the past evidence for it |
| `list_sources`, `fetch_series` | Public numbers about the world as dated readings (next section) |
| `get_picture`, `record_reading` | A satellite picture to look at, and what the agent read from it |
| `propose_idea`, `list_board` | The shared board where agents put ideas |
| `run_proposal`, `decide_idea`, `check_tracked` | The orchestrator's side of the board |
| `company_facts`, `insider_purchases` | What a company and its insiders reported to the SEC |
| `list_runs`, `get_run`, `list_datasets` | Saved work |
| `what_the_tests_say` | What the tests found so far, for when you ask for advice |
| `paper_account`, `list_paper_trades` | Your paper account, trades, wins and losses |
| `prepare_paper_buy`, `prepare_paper_exit`, `prepare_paper_sell` | A ticket for you to say yes to |

## The data

- **Prices:** [Twelve Data](https://twelvedata.com) daily bars, split-adjusted, without dividends,
  with your own free key and under their terms.
- **Insider purchases and company figures:** SEC EDGAR, free and without a key. The SEC asks
  automated clients to say who they are: set `SEC_USER_AGENT` to your name and a real email address,
  or it refuses the request.

- **Everything below** is free and needs no key (the two SEC rows need `SEC_USER_AGENT`).
  `fetch_series` turns it into readings, and the idea `public_signal` buys after a reading that is
  far from its own recent past. `earnings_dates` feeds two other ideas: `earnings_move` buys after a
  strong first reaction to a report, `drop_without_news` after a sharp drop that no report explains.

Company figures are worked out from what had been filed by that day. A number that a company corrects
later never reaches back into the past.

| Source | What it says | From | Counts as known |
|---|---|---|---|
| `satellite` | Brightness, plants, water or bare ground of a place, monthly, 10 m pictures | 2019 | When the picture was published |
| `wikipedia_views` | Readers of a company's or product's page | 2015 | 2 days after the week |
| `news` | How much and in what tone the news covers a phrase (GDELT) | 2017 | 1 day after the week |
| `company_figures` | Sales growth, inventory against sales, margins, cash against profit, share count (SEC) | 2009 | 22:00 on the day it was filed |
| `earnings_dates` | When a company reported its results (SEC) | 2004 | The minute it was filed |
| `short_interest` | Shares sold short and not bought back, twice a month (FINRA) | 2018 | 9 trading days after the count |
| `short_volume` | Share of off-exchange trading that was short (FINRA) | 2018 | 18:00 the same day |
| `ship_calls` | Ships at a port or chokepoint (IMF PortWatch) | 2019 | 2 weeks after the week |
| `futures_positions` | Net bets of large speculators (CFTC) | 2000 | 6 days later, more in shutdowns |

A free satellite pixel is 10 m wide, so a car is half a pixel: it cannot count cars. A number an AI
reads from a picture counts only from the moment it is written down, because an AI may already know
what happened after an old picture was taken.

Settings are environment variables, listed in `.env.example`. `ont check` tries
each source with your settings.

## A team of agents

```sh
ont stocks my-stocks <TICKERS> --insiders   # download real prices once
ont team --dataset my-stocks --agents 3 --rounds 1
```

Several agents, each with its own angle (filings, satellite, attention, trade, prices, short
selling), put ideas on a board. One orchestrator then drops the weak ones, tests a few and tracks
what holds up **on paper**. `--rounds 0 --every 60` repeats every hour until you stop it.

- On made-up stocks only the price and filings agents take part: there is no real place or news to
  look at.
- Proposers cannot test, so they cannot keep trying until something looks good.
- Every test by anyone counts against all ideas, earlier and later, on any stocks.
- An idea that loses or cannot be told from luck is closed by the engine, not by an agent's opinion.
- A tracked idea is frozen. Only purchases after that day, on newer prices, count for it.

Each agent is a run of Claude Code, Codex or Grok Build that can use these tools and, for proposers,
web search. It gets no shell and no way to open your files. Other agents can take part by hand:
connect them with `--role` and use the `proposer` or `orchestrator` prompt that the server offers.

### Which AI does the work

Install at least one and sign in with its own command. Your sign-in stays with that program; nothing
here reads or saves it.

| Agent | Program | Sign in with |
|---|---|---|
| Claude | Claude Code (`claude`) | `claude auth login` |
| Codex | Codex (`codex`) | `codex login` |
| Grok | Grok Build 2 or newer (`grok`) | `grok login` |

```sh
ont agents                                      # who is ready, how much plan is left
ont team --dataset my-stocks                    # the first one ready does the work
ont team --dataset my-stocks --agent codex grok # these two share it
```

- When the plan of one is used up, the next one finishes its work. When all are, the team waits until
  a plan starts over.
- Without `--agent`, Claude comes first, then Codex, then Grok. `--agent claude:opus` picks a model.
- An API key is billed for every use, so it is never used unless you add `--pay-per-use`.
- `--budget` caps each run in dollars (default 1.00) for Claude only. Codex and Grok have no such cap.
- A blind test is always taken by one agent, since two could not be compared.
- Codex and Grok say how much plan is left at any time, Claude only after its next run.

## Blind practice on the past

```sh
ont blind --dataset my-stocks
```

It shows the saved series that fit the stocks; `--series` picks them by hand.

Agents judge real past moments without knowing what they look at, and the engine already knows what
happened next, so years of practice take minutes. A question shows a chart, public numbers and, for a
satellite series, a place a year earlier and now. Names, dates, places and price levels are gone.

- An AI can remember old markets. So everything is shown relative to the market and in units of the
  stock's usual move, and a stock whose ticker the agent guesses is left out of the score.
- Agents learn on the oldest years. A new lesson is kept only if it helps on later questions.
- The newest fifth of the time is a final test nobody learns from. Every look at it is counted and
  raises the bar.
- Lessons that pass the final test on real data are given to the agents of `agent team`.

Blinding lowers the risk that an AI remembers, it cannot remove it. Only new prices can: that is what
paper tracking on the board is for.

## Paper trades

```sh
ont account     # once: connect your free Alpaca paper account
```

Then talk to your agent: "what looks good?", "buy $500 of AAPL and sell when we are up 20%", "how are
we doing?", "sell it". It starts with what the tests found, also when that is nothing, and what it
says is a suggestion, not financial advice, at your own risk.

1. The agent writes a ticket: the stock, the most it can cost, the exit rule and whether any test
   backs it, in plain words. The line about the test is written by the engine, not by the agent.
2. You say yes, in Ontivum or with `ont confirm`. No tool lets an agent say it.
3. `ont paper` lists every trade with its win or loss, next to SPY over the same
   days.

| Exit rule | Who carries it out | With everything closed here |
|---|---|---|
| Sell when up 20% | An order that waits at Alpaca | Works |
| Sell when down 10% | An order that waits at Alpaca | Works. A sudden drop can sell for less |
| Sell on a date | Ontivum, when it next looks | Waits until you open it |

- Alpaca drops waiting orders after 90 days. They are renewed when you open Ontivum, so do that at
  least every two months.
- After a purchase, the exit prices are set again from the price you really paid. If it buys while
  everything here is closed, they stay up to 1% off until you open it.
- Exit rules work only during regular market hours and with whole shares.
- One trade per stock at a time, never with borrowed money, never short.
- Prices come from the IEX exchange, a few percent of all trading. Paper fills leave out fees,
  dividends and the effect of your own order.

**Real money cannot be reached.** Orders can go to Alpaca's paper address and nowhere else, no
setting changes that, and keys that look like live ones are refused before they are sent.
`scripts/guard.sh` fails if order code appears in any file but `paper/broker.py`, or if that file
names another address. An agent that you give a shell on your computer can run any command there,
this one included, so the yes only protects you from agents that use these tools.

Keys are kept in the macOS Keychain, in the item that the Ontivum Trade app uses. Elsewhere, set
`ALPACA_PAPER_KEY_ID` and `ALPACA_PAPER_SECRET_KEY`.

## What a verdict means

A test reports the average result per trade against the average of the same stocks over the same days,
with a range that allows for luck. Stocks picked today did well in the past, so beating the index with
them proves nothing. The range groups trades by month, or by longer blocks for long holds, and widens
with every setting anyone tries, on any stocks. Old verdicts are judged again with today's count.

- `positive_in_backtest`: the whole range is above zero, it also beat the benchmark, and at most
  5% of the trades lack a result. It can still fail on new data.
- `no_reliable_edge`: it cannot be told apart from luck. This is the usual answer.
- `negative_in_backtest`: the whole range is below zero.
- `not_enough_data`: under 30 trades or 12 separate periods, or the agent had read lessons learned
  from the same years, so only newer prices can confirm it.

Known limits: stocks chosen today are survivors, so results look better than they were; fills are
modeled at the next open plus spread and slippage; taxes are left out.

House risk rules, the same for everyone and scaled to the account: at most 1% lost per position, 5%
open risk, 24% in one stock, five positions, and no new entries after a 3% day or 6% week loss.

## Code

- `engine/`: the backtest engine. `ideas.py` rules, `portfolio.py` many trades in one account,
  `walkforward.py` folds, `metrics.py` numbers and verdict, `research.py` ties them together.
- `ontivum/`: the command. `commands.py` tells a command from a question, `views.py` collects what is
  shown, `plain.py` prints it, `app.py` draws it full screen with `parts.py` and `charts.py`, and
  `agent/talk.py` carries messages to agents at work.
- `agent/`: the tools, the MCP server, the sources (`outside.py`, `satellite.py`), the board and the
  team, `agents.py`, which starts Claude, Codex and Grok, and `public_data.py`, the only file allowed
  to use the network for data.
- `paper/`: paper trades. `broker.py` is the only file that can send an order, `trades.py` keeps
  tickets, exit rules and results. `engine/` and the agents that test ideas cannot import it.
- `dashboard/`: read-only view of saved tests.
- `scripts/verify.sh`: lint, all tests and the guard against orders, brokers and secrets. Run it as a
  normal user; one test checks folder permissions, which root bypasses.

No order logic and no broker: that holds for `engine/` and the agents that test ideas.
`paper/` is the only exception.

## Who made it

[Okkutsuuu](https://github.com/okkutsuuu), with Claude writing code. Found a problem?
[Open an issue](https://github.com/okkutsuuu/ont/issues).

## License

[MIT](LICENSE). It covers the code. The data it downloads stays under the terms of each source.

ont is not connected to or endorsed by Alpaca, Twelve Data, Anthropic, OpenAI or xAI.
