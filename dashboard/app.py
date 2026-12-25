"""Read-only dashboard over saved tests: streamlit run dashboard/app.py

It opens files under the data folder and shows them. It has no way to fetch data, run
a test or place an order.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.board import board  # noqa: E402
from agent.workspace import Workspace  # noqa: E402
from engine.research import DISCLAIMER  # noqa: E402

SURFACE, INK, MUTED, GRID = "#111214", "#efefef", "#9c9c9c", "#26282c"
SERIES = {"This idea": "#338ced", "Same stocks, held": "#e76624", "Benchmark, held": "#00a888"}
VERDICTS = {
    "positive_in_backtest": ("▲", "Beat luck in this data", "#0aac23"),
    "no_reliable_edge": ("■", "No reliable edge", "#d28e05"),
    "negative_in_backtest": ("▼", "Lost money beyond bad luck", "#eb6263"),
    "not_enough_data": ("?", "Not enough data to say", "#9c9c9c"),
}
CSS = """<style>
.block-container {padding-top: 2.6rem; max-width: 1180px;}
.verdict {border: 1px solid #2a2c30; border-left: 4px solid var(--c); border-radius: 6px;
  padding: 18px 22px; background: #1a1b1e; margin: 4px 0 18px;}
.verdict h2 {font-size: 1.6rem; margin: 0 0 4px; padding: 0;}
.verdict p {margin: 0; color: #c9c9c9; max-width: 70ch;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-variant-numeric: tabular-nums;}
</style>"""


def pct(v, digits: int = 1, sign: bool = True) -> str:
    return "not enough data" if v is None or pd.isna(v) else f"{v:{'+' if sign else ''}.{digits}%}"


def name(idea: str) -> str:
    return idea.replace("_", " ").capitalize()


def plain(text: str) -> str:
    """An agent's words as they are: a link or picture in them must not load anything."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|$:~&])", r"\\\1", " ".join(str(text).split()))


def layout(fig: go.Figure, height: int, fmt: str) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=34, b=8), paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, font=dict(color=MUTED, size=13), hovermode="x unified",
        hoverlabel=dict(bgcolor="#1a1b1e", font_color=INK),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font_color=INK))  # fmt: skip
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#4a4d52", tickformat=fmt)
    return fig


def curves(equity: pd.DataFrame, start: float) -> go.Figure:
    fig = go.Figure()
    cols = ("backtest_equity_usd", "same_stocks_held_usd", "benchmark_held_usd")
    for (label, color), col in zip(SERIES.items(), cols, strict=True):
        if equity[col].notna().any():
            fig.add_scatter(x=equity["date"], y=equity[col] / start - 1, name=label, mode="lines",
                            line=dict(color=color, width=2), hovertemplate="%{y:+.1%}")  # fmt: skip
    return layout(fig, 380, "+.0%")


def drawdown(equity: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=equity["date"], y=equity["backtest_drawdown"], mode="lines", fill="tozeroy",
                    line=dict(color=SERIES["This idea"], width=2), name="Drawdown",
                    fillcolor="rgba(51,140,237,0.18)", hovertemplate="%{y:.1%}")  # fmt: skip
    return layout(fig, 200, ".1%")


def fold_bars(folds: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    x = [f"from {d[:7]}" for d in folds["test_start"]]
    fig.add_bar(x=x, y=folds["account_return"], marker=dict(color=SERIES["This idea"],
                cornerradius=4), width=0.55, name="Account return",
                hovertemplate="%{y:+.1%}")  # fmt: skip
    return layout(fig, 260, "+.0%")


def show(ws: Workspace, run: dict) -> None:
    folder = ws.run_folder(run["run"])
    equity = pd.read_parquet(folder / "equity.parquet")
    trades = pd.read_parquet(folder / "trades.parquet")
    folds = pd.read_parquet(folder / "folds.parquet")
    proof, strategy = run["evidence"], run["strategy"]

    if run["synthetic"]:
        st.warning("**Synthetic demo.** These prices are random numbers, not market data.")
    st.title(name(run["idea"]))
    st.caption(f"Backtest on {len(run['symbols'])} stocks, {run['period']['first_test_session']} "
               f"to {run['period']['last_session']}, starting with "
               f"\\${run['rules']['account_usd']:,.0f}. "
               f"Source: {plain(run['data_source'])}.")  # fmt: skip
    mark, words, color = VERDICTS[proof["verdict"]]
    st.markdown(f'<div class="verdict" style="--c:{color}"><h2>{mark} {words}</h2>'
                f'<p>{proof["meaning"]}</p></div>', unsafe_allow_html=True)  # fmt: skip

    a, b, c, d = st.columns(4)
    a.metric("Account return", pct(strategy["total_return"]))
    b.metric("Same stocks, held", pct(run["same_stocks_held"]["total_return"]))
    c.metric("Worst drop", pct(strategy["max_drawdown"]))
    d.metric("Money invested on average", pct(strategy["average_invested"], 0, False))
    if proof.get("trades_without_result"):
        st.caption(f"{proof['trades_without_result']} opened trades have no result and are not in "
                   "these numbers.")  # fmt: skip
    if proof["low"] is not None:
        st.caption(f"Average {proof['measure']}: {pct(proof['mean'], 2)}, likely between "
                   f"{pct(proof['low'], 2)} and {pct(proof['high'], 2)} after counting "
                   f"{proof['configurations_tried']} setting(s) tried on them.")  # fmt: skip

    st.subheader("Growth compared with holding")
    st.plotly_chart(curves(equity, run["rules"]["account_usd"]), width="stretch")
    st.subheader("Drop from the highest point")
    st.plotly_chart(drawdown(equity), width="stretch")
    if len(folds) > 1:
        st.subheader("Each test period")
        st.plotly_chart(fold_bars(folds), width="stretch")
        if len(run["configurations"]) > 1:
            st.caption("Settings were chosen on the years before each period, never on it.")

    closed = trades[trades["net_pnl_usd"].notna()].iloc[::-1]
    st.subheader(f"Trades ({len(closed)})")
    closed = closed.assign(exit_reason=[
        "Stop" if r.startswith("stop") else "Delisted" if r.startswith("delisted")
        else f"Held {json.loads(p)['hold_days']} days"
        for r, p in zip(closed["exit_reason"], closed["params_json"], strict=True)])  # fmt: skip
    st.dataframe(
        closed[["symbol", "entry_session", "exit_session", "entry_px_usd", "exit_px_usd",
                "net_pnl_usd", "net_return", "excess_return", "exit_reason"]],
        hide_index=True, width="stretch", height=320, column_config={
            "symbol": "Stock", "entry_session": "Bought", "exit_session": "Sold",
            "entry_px_usd": st.column_config.NumberColumn("Buy price", format="$%.2f"),
            "exit_px_usd": st.column_config.NumberColumn("Sell price", format="$%.2f"),
            "net_pnl_usd": st.column_config.NumberColumn("Net result", format="dollar"),
            "net_return": st.column_config.NumberColumn("Net return", format="percent"),
            "excess_return": st.column_config.NumberColumn("Versus benchmark", format="percent"),
            "exit_reason": "Why sold"})  # fmt: skip
    with st.expander("Settings, signals and test periods as tables"):
        st.json(dict(configurations=run["configurations"], plan=run["plan"], rules=run["rules"],
                     signals=run["signals"], engine_commit=run["engine_commit"]))  # fmt: skip
        st.dataframe(folds, hide_index=True)
    st.subheader("What this cannot tell you")
    st.markdown("\n".join(f"- {plain(x)}" for x in run["caveats"] + run["data_notes"]))


STATES = {"proposed": "Waiting", "tested": "Tested", "tracking": "Tracked on paper",
          "closed": "Closed"}  # fmt: skip


def show_board(ideas: list[dict]) -> None:
    st.title("Idea board")
    st.caption("Agents propose, one orchestrator tests and tracks. Nothing here is bought, and "
               "nothing here is a recommendation.")  # fmt: skip
    for col, (state, words) in zip(st.columns(4), STATES.items(), strict=True):
        col.metric(words, sum(x["state"] == state for x in ideas))
    for x in reversed(ideas):
        verdict = VERDICTS[x["verdict"]] if "verdict" in x else None
        mark = f"{verdict[0]} {verdict[1]}" if verdict else "Not tested"
        with st.expander(f"{plain(x['title'])}  ·  {STATES[x['state']]}  ·  {mark}"):
            fake = "**Synthetic prices.** " if x.get("synthetic") else ""
            st.text(f"Why it could work: {x['why']}\nWrong if: {x['wrong_if']}")
            st.caption(f"{fake}{name(x['idea'])} on {len(x['symbols'])} stocks in "
                       f"{plain(x['dataset'])}, "
                       f"proposed by {plain(x['agent'])} on {x['proposed_at'][:10]}")  # fmt: skip
            if x.get("reason"):
                st.text(f"Orchestrator: {x['reason']}")
            if x["checks"]:
                st.dataframe([dict(Checked=c["at"][:10], Trades=c["trades"],
                                   Result=pct(c["total_return"]), Verdict=VERDICTS[c["verdict"]][1])
                              for c in x["checks"]], hide_index=True)  # fmt: skip


def main() -> None:
    st.set_page_config(page_title="Ontivum", page_icon="◆", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ws = Workspace()
    runs, ideas = ws.runs(), list(board(ws).values())
    if ideas and st.sidebar.segmented_control(
            "View", ["Saved tests", "Idea board"], default="Saved tests",
            label_visibility="collapsed") == "Idea board":  # fmt: skip
        show_board(ideas)
        st.divider()
        st.caption(DISCLAIMER)
        return
    if not runs:
        st.title("No tests yet")
        st.write("Ask your agent to test an idea, or run `python -m agent demo` to see an example.")
        return
    with st.sidebar:
        st.markdown("### ◆ Ontivum")
        by_id = {r["run"]: r for r in runs}
        picked = st.radio("Saved tests, newest first", list(by_id), format_func=lambda k: (
            f"{VERDICTS[by_id[k]['evidence']['verdict']][0]} {name(by_id[k]['idea'])} · "
            f"{by_id[k]['dataset']} · {by_id[k]['created_at'][:10]}"))  # fmt: skip
        st.caption("  \n".join(f"{m} {w}" for m, w, _ in VERDICTS.values()))
    show(ws, by_id[picked])
    st.divider()
    st.caption(json.loads((ws.run_folder(picked) / "summary.json").read_text())["disclaimer"])


main()
