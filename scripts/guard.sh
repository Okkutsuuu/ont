#!/usr/bin/env bash
# Grep guard. Fails (exit 1) on:
#   - broker / exchange / order SDK imports or order-endpoint strings in engine/, tools/, tests/,
#     agent/, dashboard/, ontivum/ and paper/. Only paper/broker.py may name the order endpoint, and
#     only at Alpaca's paper address: any other web address in that file fails, a live account's
#     included
#   - paper trades reaching the engine: engine/, tools/ and the team, board and blind test of
#     agent/ may not import paper/, so a test result never depends on a trade
#   - HTTP client or data-fetch imports in the same folders except tests/; only
#     agent/public_data.py, the read-only public-data client, and paper/broker.py may open a
#     connection
#   - anything that looks like an email address, API key, private key or User-Agent string in
#     any tracked or new (non-ignored) file of the repo: root .md files and .firm included. No
#     exemption, path skip or allowlist anywhere.
# Usage: scripts/guard.sh [root]   (default: the current directory)
set -uo pipefail
cd "${1:-.}" || exit 2
fail=0
Q="[\"']"

SDK='^[[:space:]]*(import|from)[[:space:]]+(alpaca|alpaca_trade_api|ib_insync|ib_async|ibapi|ibkr|robin_stocks|schwab|tda|tdameritrade|oandapyV20|oanda|ccxt|binance|coinbase|cbpro|kraken|krakenex|tradier|webull|pyetrade|etrade|tastytrade|tastyworks|questrade|kiteconnect|upstox|fxcm|degiro|bitfinex|bitmex|tradestation|lumibot)([.[:space:]]|$)'
ENDPOINT="submit_order|place_order|placeOrder|create_order|cancel_order|order_send|/v[0-9]+/orders|/orders([/?[:space:]]|$Q|\$)|api\.alpaca\.markets|paper-api\.|/iserver/|/trade/v[0-9]"
HTTP='^[[:space:]]*(import|from)[[:space:]]+(requests|httpx|urllib3|urllib|http|aiohttp|socket|ssl|websocket|websockets|pycurl|grpc|ftplib|smtplib|xmlrpc|yfinance|twelvedata|edgar|sec_edgar_downloader)([.[:space:]]|$)|urlopen\('
ADDRESS='[a-z0-9.-]*\.(markets|com|net|org|io|dev|app|co)([^a-z0-9_]|$)|https?://[^{]'
PAPER_ONLY=":(paper-api|data)\.alpaca\.markets$Q\$|:alpaca\.markets,\$"
PAPER='^[[:space:]]*(import|from)[[:space:]]+paper([.[:space:]]|$)'
EMAIL='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
KEYS="AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|BEGIN [A-Z ]*PRIVATE KEY|(api[_-]?key|apikey|secret|token|passwd|password)$Q?[[:space:]]*[:=][[:space:]]*$Q[A-Za-z0-9_/+=-]{12,}$Q"
UA="[Uu]ser-[Aa]gent$Q?[[:space:]]*[:=]|Mozilla/[0-9]"

report() {  # description, matches
  if [[ -n $2 ]]; then
    echo "GUARD FAIL: $1"
    echo "$2" | cut -c1-200
    fail=1
  fi
}
in_dirs() {  # pattern, dirs...
  local pat=$1; shift
  local d existing=()
  for d in "$@"; do [[ -d $d ]] && existing+=("$d"); done
  [[ ${#existing[@]} -eq 0 ]] && return 0
  grep -rnIE --include='*.py' "$pat" "${existing[@]}"
}
all_files() {
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git ls-files -z -co --exclude-standard
  else
    find . -type f -print0
  fi
}
in_repo() { all_files | xargs -0 grep -nIE "$1" 2>/dev/null; }

report "broker/exchange/order SDK import" \
  "$(in_dirs "$SDK" engine tools tests agent dashboard ontivum paper)"
report "order-endpoint string outside paper/broker.py" \
  "$(in_dirs "$ENDPOINT" engine tools tests agent dashboard ontivum paper |
    grep -vE '^paper/broker\.py:')"
report "web address in paper/broker.py other than Alpaca's paper account and its prices" \
  "$(grep -noiE "$ADDRESS" paper/broker.py 2>/dev/null | grep -vE "$PAPER_ONLY")"
report "paper trades imported by the engine or by agents that test ideas" \
  "$(in_dirs "$PAPER" engine tools agent | grep -vE '^agent/(server|__main__)\.py:')"
report "HTTP client / data-fetch import in engine/, tools/, agent/, dashboard/, ontivum/ or paper/" \
  "$(in_dirs "$HTTP" engine tools agent dashboard ontivum paper |
    grep -vE '^(agent/public_data|paper/broker)\.py:')"
report "email address" "$(in_repo "$EMAIL")"
report "API key / secret / private key" "$(in_repo "$KEYS")"
report "User-Agent string" "$(in_repo "$UA")"

if [[ $fail -eq 0 ]]; then echo "guard: clean"; fi
exit $fail
