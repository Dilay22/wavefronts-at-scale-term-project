import itertools
import re
import subprocess
import sys
from pathlib import Path

program = Path(sys.argv[1]).resolve()
pattern = re.compile(r"best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=\d+\.\d+")
mask = (1 << 32) - 1

def sequence(stream, size):
    def char(position):
        value = stream ^ ((position * 0x9E3779B9) & mask)
        value = ((value ^ (value >> 16)) * 0x85EBCA6B) & mask
        value = ((value ^ (value >> 13)) * 0xC2B2AE35) & mask
        return "ACGT"[(value ^ (value >> 16)) >> 30]
    return [char(position) for position in range(1, size + 1)]

def oracle(rows, columns):
    a, b = sequence(10034, rows), sequence(10035, columns)
    scores = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i, j in itertools.product(range(1, rows + 1), range(1, columns + 1)):
        scores[i][j] = max(0, scores[i-1][j-1] + (3 if a[i-1] == b[j-1] else -3),
                           scores[i-1][j] - 6, scores[i][j-1] - 6)
    cells = [(scores[i][j], i, j)
             for i, j in itertools.product(range(1, rows + 1), range(1, columns + 1))]
    return (*max(cells, key=lambda cell: cell[0]), sum(cell[0] for cell in cells) & mask)

def check(rows, columns, identifier, expected):
    result = subprocess.check_output([program, str(rows), str(columns), str(identifier)], text=True)
    match = pattern.fullmatch(result.strip())
    assert match and tuple(map(int, match.groups())) == expected, (result, expected)
    print(f"{program.stem} {rows} {columns} {identifier}")
    print(result.strip())

for rows, columns, expected in [
    (10, 10, (4, 3, 5, 53)),
    (1000, 1000, (22, 356, 813, 1026557)),
    (2000, 3000, (24, 1994, 2135, 6187447)),
    (20000, 20000, (32, 4969, 18131, 411094352)),
]:
    check(rows, columns, 0, expected)

for rows, columns in itertools.product(range(1, 9), repeat=2):
    check(rows, columns, 5, oracle(rows, columns))
for args in [[], ["0", "10", "0"], ["10", "10", "-1"], ["10", "10x", "0"]]:
    result = subprocess.run([program, *args], capture_output=True, text=True)
    assert result.returncode != 0 and not result.stdout, args
print("PASS: 4 public cases, 64 ID 5 oracle comparisons, and 4 invalid inputs")

