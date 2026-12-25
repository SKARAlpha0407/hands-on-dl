"""
title: Your own rule for a 3 or an 8
prompt: Run our first rule on 16 real pictures. It stops at the first one that it gets
    wrong. Then replace the rule with one of your own. How many pictures in a row can
    you get right?
hint: Look at the picture that broke the rule, and find a square that differs from most
    pictures of the other digit. You can join two tests with `and` or `or`, or add up
    the ink in an area, such as `p[2:7, 1:3].sum()`.
"""

# --- starter ---
import numpy as np


def rule(p):
    # p[row, column] is the ink in one square, from 0 (white) to 16 (full).
    if p[5, 2] > 4:  # ink on the lower left: a closed loop?
        return 8
    return 3


# Each line is a label and 64 squares. The letters a to g stand for 10 to 16.
examples = """
3 018aea000ca66g2003007e1000009b0000002g10000008c000402b9000cgec40
3 009ggf4008g97eb00551df10000ag7000001bg4000000e8000346g4000egg800
8 006eg50002ggg70002fgf200006gf70000ea6g3001g30g7000abbf30003eg600
3 007gge0000gcaf1000a4ga000009gb1000007g8000000g700084af2000cgg600
3 003bf80004e8de0008b3f6000119e0000000da0000001d70009826b0004aega0
8 0005fd20000c7b600009cf100018g40003f8d00007c0a70000cba8000006da00
3 007ggf8000cffgb00003ef20001ec100001gf5000003cf000004ce1000afa400
3 003dg50006f9f7000006ga00007eg300009gge3000032fa00045cge0005de820
3 00egf3000065d8000008g500000bga0001304f8006f009f005g56ee001bgge20
8 0009da10009c4f5000g40c4003f93e100029ga000004ef20000a8e30000agc00
8 00ae810002ge610000ff8f00005gga0000cffc0004g64g6008ga8g80018cec10
8 005cg70005e49f5004d6e62001eg200003fc900005c0a70003f42f00005ee700
3 04eggc1002c7eg600005ga000004g7000004g6000001fb00018aga0005ggf100
8 002ge20001cgga0004gccc0001fbg600006gd000009ee80000ac6f00002dgc00
3 003dd10000afg7000053fa000000gf1002704g8005d00e9000eb9g80003cd800
8 0068fd1001ggbf4000f98f2000agga0000dga00004fac00002f5f000008ga000
"""

for number, line in enumerate(examples.split("\n")[1:-1], start=1):
    label, squares = line.split()
    p = np.array([int(ink, 17) for ink in squares]).reshape(8, 8)
    said = rule(p)
    if said != int(label):
        print(f"Picture {number} has the label {label}. Your rule said {said}.")
        print(f"Right in a row before that: {number - 1}\n")
        for row in p:
            print("".join(" .:-=+*#%@"[ink * 9 // 16] * 2 for ink in row))
        break
else:
    print("All 16 right. The next 16 pictures may still break your rule.")
