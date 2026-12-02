"""Download and CRC-check only the weekday taxi CSV from the public Mendeley archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib


ARCHIVE = "https://data.mendeley.com/public-files/datasets/v7pspdn6sh/files/fcb8b53d-9db5-43f8-b9a5-30b304b9fc0f/file_downloaded"
HERE = Path(__file__).resolve().parent
PART_SIZE = 4 * 1024 * 1024


def fetch_range(url, start, stop):
    header = {"Range": f"bytes={start}-{stop}", "User-Agent": "Mozilla/5.0"}
    with urlopen(Request(url, headers=header), timeout=30) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not content_range.startswith(f"bytes {start}-{stop}/"):
            raise ValueError(f"Incorrect archive range {content_range!r}")
        data = response.read()
        if len(data) != stop - start + 1:
            raise EOFError("Incomplete archive range")
        return data


def member_index(member):
    total = 399941852
    first = total - 65536
    index = fetch_range(ARCHIVE, first, total - 1)
    eocd_offset = index.rindex(b"PK\x05\x06")
    _, _, _, _, count, _, central_offset, _ = struct.unpack_from("<4s4H2LH", index, eocd_offset)
    pos = central_offset - first
    for _ in range(count):
        header = struct.unpack_from("<4s6H3I5H2I", index, pos)
        if header[0] != b"PK\x01\x02":
            raise ValueError("Unexpected archive index format")
        name_len, extra_len, comment_len = header[10:13]
        name = index[pos + 46:pos + 46 + name_len].decode("utf-8" if header[3] & 0x800 else "cp437")
        if name == member:
            return header[7], header[8], header[9], header[-1], header[4]
        pos += 46 + name_len + extra_len + comment_len
    raise KeyError(member)


def download(day):
    member = f"data/Taxi trajectory data/{day}.csv"
    crc, compressed, uncompressed, offset, method = member_index(member)
    if method != 8:
        raise ValueError("Expected a DEFLATE member")
    head = struct.unpack("<4s5H3I2H", fetch_range(ARCHIVE, offset, offset + 29))
    start = offset + 30 + head[-2] + head[-1]
    segments = [(i, min(PART_SIZE, compressed - i)) for i in range(0, compressed, PART_SIZE)]
    pieces_dir = HERE / f"taxi-{day}-parts"
    pieces_dir.mkdir(exist_ok=True)

    def fetch_part(segment):
        position, length = segment
        name = pieces_dir / f"{position}.part"
        if not name.is_file() or name.stat().st_size != length:
            error = None
            for _ in range(3):
                try:
                    payload = fetch_range(ARCHIVE, start + position, start + position + length - 1)
                    name.write_bytes(payload)
                    print(f"Received {position:,}–{position + length - 1:,}", flush=True)
                    break
                except (OSError, EOFError) as exc:
                    error = exc
            else:
                raise RuntimeError(f"Unable to retrieve archive segment {position}") from error
        return name

    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(fetch_part, segments))
    inflater = zlib.decompressobj(-zlib.MAX_WBITS)
    temp = HERE / f"nanjing_taxis_{day}.csv.partial"
    size = digest = 0
    with temp.open("wb") as output:
        for name in files:
            chunk = inflater.decompress(name.read_bytes())
            digest = zlib.crc32(chunk, digest)
            size += output.write(chunk)
    if not inflater.eof or digest != crc or size != uncompressed:
        raise ValueError("Taxi member failed its ZIP integrity check")
    final = temp.with_suffix("")
    temp.replace(final)
    print(f"Verified {final.name}, {size:,} bytes; CRC32 {crc:08x}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", choices=("2019-10-17", "2019-10-18"), default="2019-10-17")
    download(parser.parse_args().date)

