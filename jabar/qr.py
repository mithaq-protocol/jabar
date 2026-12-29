"""QR encoder from scratch (byte mode, ECC M) + PNG writer. Stdlib only.
Ported from SuperAI (Mohammed's own codebase)."""
import struct, zlib

def _png_gray(pixels, w, h):
    raw=b"".join(b"\x00"+bytes(row) for row in pixels)
    def chunk(t,d):
        c=t+d; return struct.pack(">I",len(d))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,0,0,0,0))
            +chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))

_QR_TABLE = {
    1: (10, 1, 16, (), 0),
    2: (16, 1, 28, (6, 18), 7),
    3: (26, 1, 44, (6, 22), 7),
    4: (18, 2, 32, (6, 26), 7),
    5: (24, 2, 43, (6, 30), 7),
    6: (16, 4, 27, (6, 34), 7),
}
QR_MAX_BYTES = 106  # version 6-M byte-mode capacity


def _gf_mul(x: int, y: int) -> int:
    z = 0
    while y:
        if y & 1:
            z ^= x
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
        y >>= 1
    return z


def _rs_divisor(degree: int) -> list[int]:
    result = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(len(result)):
            result[j] = _gf_mul(result[j], root)
            if j + 1 < len(result):
                result[j] ^= result[j + 1]
        root = _gf_mul(root, 0x02)
    return result


def _rs_remainder(data: list[int], divisor: list[int]) -> list[int]:
    result = [0] * len(divisor)
    for byte in data:
        factor = byte ^ result.pop(0)
        result.append(0)
        for i in range(len(divisor)):
            result[i] ^= _gf_mul(divisor[i], factor)
    return result


def _qr_data_codewords(payload: bytes, version: int) -> list[int]:
    _, blocks, per_block, _, _ = _QR_TABLE[version]
    capacity_bits = blocks * per_block * 8
    bits: list[int] = []

    def append(value: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            bits.append((value >> i) & 1)

    append(0b0100, 4)               # byte mode
    append(len(payload), 8)         # length (versions 1-9)
    for byte in payload:
        append(byte, 8)
    append(0, min(4, capacity_bits - len(bits)))       # terminator
    append(0, (-len(bits)) % 8)                        # byte align
    pad = 0xEC
    while len(bits) < capacity_bits:
        append(pad, 8)
        pad ^= 0xEC ^ 0x11
    return [int("".join(str(b) for b in bits[i:i + 8]), 2)
            for i in range(0, len(bits), 8)]


def _qr_final_bits(payload: bytes, version: int) -> list[int]:
    ecc_len, blocks, per_block, _, remainder = _QR_TABLE[version]
    data = _qr_data_codewords(payload, version)
    divisor = _rs_divisor(ecc_len)
    data_blocks, ecc_blocks = [], []
    for i in range(blocks):
        block = data[i * per_block:(i + 1) * per_block]
        data_blocks.append(block)
        ecc_blocks.append(_rs_remainder(block, divisor))
    codewords: list[int] = []
    for i in range(per_block):
        codewords.extend(block[i] for block in data_blocks)
    for i in range(ecc_len):
        codewords.extend(block[i] for block in ecc_blocks)
    bits: list[int] = []
    for byte in codewords:
        bits.extend((byte >> i) & 1 for i in range(7, -1, -1))
    bits.extend([0] * remainder)
    return bits


def _format_bits(mask: int) -> int:
    """15-bit format information for ECC level M (indicator 00)."""
    data = (0b00 << 3) | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return ((data << 10) | rem) ^ 0x5412


_MASK_FUNCS = [
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
]


def _qr_base_matrix(version: int):
    """Matrix with function patterns; data modules left as None."""
    size = 17 + 4 * version
    modules: list[list[bool | None]] = [[None] * size for _ in range(size)]
    function = [[False] * size for _ in range(size)]

    def set_fn(x: int, y: int, value: bool) -> None:
        if 0 <= x < size and 0 <= y < size:
            modules[y][x] = value
            function[y][x] = True

    for i in range(size):  # timing patterns
        set_fn(6, i, i % 2 == 0)
        set_fn(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finders
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                dist = max(abs(dx), abs(dy))
                set_fn(cx + dx, cy + dy, dist != 2 and dist != 4)
    centres = _QR_TABLE[version][3]
    for cy in centres:  # alignment patterns
        for cx in centres:
            if (cx, cy) in ((centres[0], centres[0]),
                            (centres[0], centres[-1]),
                            (centres[-1], centres[0])):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    set_fn(cx + dx, cy + dy, max(abs(dx), abs(dy)) != 1)
    _draw_format(modules, function, 0)  # reserve format modules
    return modules, function


def _draw_format(modules, function, mask: int) -> None:
    size = len(modules)
    bits = _format_bits(mask)

    def bit(i: int) -> bool:
        return ((bits >> i) & 1) != 0

    def set_fn(x: int, y: int, value: bool) -> None:
        modules[y][x] = value
        function[y][x] = True

    for i in range(6):
        set_fn(8, i, bit(i))
    set_fn(8, 7, bit(6))
    set_fn(8, 8, bit(7))
    set_fn(7, 8, bit(8))
    for i in range(9, 15):
        set_fn(14 - i, 8, bit(i))
    for i in range(8):
        set_fn(size - 1 - i, 8, bit(i))
    for i in range(8, 15):
        set_fn(8, size - 15 + i, bit(i))
    set_fn(8, size - 8, True)  # dark module


def _penalty(m: list[list[bool]]) -> int:
    size = len(m)
    score = 0
    lines = list(m) + [[m[r][c] for r in range(size)] for c in range(size)]
    for line in lines:  # rule 1: runs of >= 5
        run, colour = 1, line[0]
        for cell in line[1:]:
            if cell == colour:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run, colour = 1, cell
        if run >= 5:
            score += 3 + (run - 5)
        bits = "".join("1" if cell else "0" for cell in line)  # rule 3
        for pattern in ("10111010000", "00001011101"):
            start = 0
            while True:
                idx = bits.find(pattern, start)
                if idx < 0:
                    break
                score += 40
                start = idx + 1
    for r in range(size - 1):  # rule 2: 2x2 blocks
        for c in range(size - 1):
            if m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                score += 3
    dark = sum(sum(row) for row in m)  # rule 4: dark proportion
    percent = dark * 100 / (size * size)
    score += int(abs(percent - 50) // 5) * 10
    return score


def qr_matrix(text) -> list[list[bool]]:
    if isinstance(text, str):
        payload = text.encode("utf-8")
    elif isinstance(text, (bytes, bytearray)):
        payload = bytes(text)
    else:
        raise TypeError("text must be str or bytes")
    if not payload:
        raise ValueError("text must not be empty")
    version = None
    for v in range(1, 7):
        _, blocks, per_block, _, _ = _QR_TABLE[v]
        if 4 + 8 + 8 * len(payload) <= blocks * per_block * 8:
            version = v
            break
    if version is None:
        raise ValueError(
            f"text too long for QR version 6-M byte mode "
            f"({len(payload)} bytes > {QR_MAX_BYTES})")

    bits = _qr_final_bits(payload, version)
    base, function = _qr_base_matrix(version)
    size = len(base)
    # Place data bits in the standard zigzag, skipping column 6.
    placed: list[list[bool | None]] = [row[:] for row in base]
    i = 0
    right = size - 1
    while right >= 1:
        if right == 6:
            right = 5
        upward = ((right + 1) & 2) == 0
        for vert in range(size):
            y = size - 1 - vert if upward else vert
            for x in (right, right - 1):
                if not function[y][x]:
                    placed[y][x] = bool(bits[i]) if i < len(bits) else False
                    i += 1
        right -= 2

    best, best_score = None, None
    for mask in range(8):
        candidate = [[bool(cell) for cell in row] for row in placed]
        func_copy = [row[:] for row in function]
        mask_fn = _MASK_FUNCS[mask]
        for r in range(size):
            for c in range(size):
                if not function[r][c] and mask_fn(r, c):
                    candidate[r][c] = not candidate[r][c]
        _draw_format(candidate, func_copy, mask)
        score = _penalty(candidate)
        if best_score is None or score < best_score:
            best, best_score = candidate, score
    return best


def qr_png(text, scale=10, border=4):
    matrix = qr_matrix(text)
    n = len(matrix); size = (n + 2*border) * scale
    rows = []
    for y in range(size):
        my = y//scale - border
        row = bytearray()
        for x in range(size):
            mx = x//scale - border
            dark = 0 <= mx < n and 0 <= my < n and matrix[my][mx]
            row.append(0 if dark else 255)
        rows.append(bytes(row))
    return _png_gray(rows, size, size)
