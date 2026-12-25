"""The Ontivum logo and name in terminal characters.

Each row is (characters, their colours, the colours behind them): w white, b blue, r red, and a
space for the black ground. Only half and quarter blocks, which terminals draw without gaps. Made
from the drawing of the logo with its thin gaps closed, because at this size they looked like holes.
Do not edit by hand.
"""

COLOURS = {"w": "#FFFFFF", "b": "#3D6BFF", "r": "#E5173A"}

# the O alone: 11 columns, 4 rows
MARK = (
    (
        "▗▟██████▀▄▖",
        "wwwwwwwwwbr",
        "        b  ",
    ),
    (
        "█████▀▘▀█▀█",
        "wwwwwwwbrrw",
        "     bbr w ",
    ),
    (
        "███▀█▀█▀███",
        "wwwwbbrrwww",
        "   b r w   ",
    ),
    (
        "▝▀█▀█▗▘██▛▘",
        "wwbbrwrwwww",
        "   r rw    ",
    ),
)

# 56 columns, 3 rows
NAME = (
    (
        "▄████▗▀▄ ▝▀▀▀▀▜▙▖ ▀▀▀▀▀▀▀ █▌ ▜▙   ▟▛ ▐█    █▌ ▀▀▀▀▀▀▀▀█▄",
        "wwwwwbwr wwwwwwww wwwwwww ww ww   ww ww    ww wwwwwwwwww",
        "     wb                                                 ",
    ),
    (
        "███▀▗▘▀█ ▐█    █▌   ▐█    █▌  ▜▙ ▟▛  ▐█    █▌ █▌  ██  ▐█",
        "wwwwrbrw ww    ww   ww    ww  ww ww  ww    ww ww  ww  ww",
        "   bbrw                                                 ",
    ),
    (
        "▀▘▗▘▗██▀ ▐█    █▌   ▐█    █▌   ▀▟▛   ▝█▄▄▄▟▛▘ █▌  ██  ▐█",
        "wwrbwwww ww    ww   ww    ww   www   wwwwwwww ww  ww  ww",
        " bbrr                                                   ",
    ),
)

# 75 columns, 4 rows
NAME_BIG = (
    (
        "▗▟██████▀▄▖  ████████▖  █████████▌ ██ ▝██▖    ██▘ ██     ▐█▌ ▐███████████▙▖",
        "wwwwwwwwwrr  wwwwwwwww  wwwwwwwwww ww wwww    www ww     www wwwwwwwwwwwwww",
        "        b                                                                  ",
    ),
    (
        "█████▀▘▀█▀█  ▄▄     ██     ▗▄▖     ██  ▝██▖ ▗██▘  ██     ▐█▌ ▗▄▖   ▗▄▖   ██",
        "wwwwwwwbrrw  ww     ww     www     ww  wwww wwww  ww     www www   www   ww",
        "     bbr w                                                                 ",
    ),
    (
        "███▀█▀█▀███  ██     ██     ▐█▌     ██   ▝██▗██▘   ██     ▐█▌ ▐█▌   ▐█▌   ██",
        "wwwwbbrrwww  ww     ww     www     ww   wwwwwww   ww     www www   www   ww",
        "   b r w                                                                   ",
    ),
    (
        "▝▀█▀██▘██▛▘  ██     ██     ▐█▌     ██    ▝▚██▘    ▝▜██████▀  ▐█▌   ▐█▌   ██",
        "wwbbrrrwwww  ww     ww     www     ww    wwwww    wwwwwwwww  www   www   ww",
        "   r  w                                                                    ",
    ),
)
