"""
title: Change one square of ink
prompt: Press Run. The code prints a handwritten 3 twice, first as the numbers that the
    computer sees and then as a picture. Now change some ink and run it again. Then try
    to close the left side of the 3, so that it reads as an 8.
hint: To close the lower loop, set `picture[4, 2]`, `picture[5, 1]` and `picture[6, 1]`
    to 16. For the upper loop, try `picture[2, 1]` and `picture[3, 2]`.
"""

# --- starter ---
import numpy as np

# One picture: 8 rows of 8 squares, from 0 (white paper) to 16 (full ink).
picture = np.array(
    [
        [0, 0, 7, 16, 16, 14, 0, 0],
        [0, 0, 16, 12, 10, 15, 1, 0],
        [0, 0, 10, 4, 16, 10, 0, 0],
        [0, 0, 0, 9, 16, 11, 1, 0],
        [0, 0, 0, 0, 7, 16, 8, 0],
        [0, 0, 0, 0, 0, 16, 7, 0],
        [0, 0, 8, 4, 10, 15, 2, 0],
        [0, 0, 12, 16, 16, 6, 0, 0],
    ]
)

# Row 5, column 2. Both are counted from 0, so this is the sixth row, third square.
picture[5, 2] = 0  # change me: try 16

print(picture)
print()
for row in picture:
    print("".join(" .:-=+*#%@"[ink * 9 // 16] * 2 for ink in row))
