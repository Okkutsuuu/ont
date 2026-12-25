"""Paper trades: pretend money on Alpaca's paper account, and nothing else.

    broker.py   the only file that talks to Alpaca, and only to its paper address
    trades.py   tickets, the person's yes, exit rules, and what became of each trade
    tools.py    what an agent may do: look, suggest and prepare a trade, never place one

Kept apart from engine/ on purpose: a test never sees a paper trade and engine/ cannot import this.
"""
