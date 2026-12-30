#!/usr/bin/env python3

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib


SECTOR = 2048
HEADER = struct.Struct("<4sIQIBB2x")
INDEX = struct.Struct("<I")
PLAIN = 0x80000000
OFFSET_MASK = PLAIN - 1
INDEX_BATCH = 16_384
MAX_READ_BLOCK = 1 << 20
DEFLATE_WINDOW = -15
DEFAULT_THRESHOLD = 0.75

UPDATE_FILES = {
	"/PSP_GAME/SYSDIR/UPDATE/DATA.BIN",
	"/PSP_GAME/SYSDIR/UPDATE/EBOOT.BIN",
}


class FormatError(ValueError):
	"""An invalid or unsupported image format."""


def ceil_div(value, unit):
	return (value + unit - 1) // unit


def read_exact(stream, size, label):
	data = stream.read(size)
	if len(data) != size:
		raise FormatError(f"Truncated {label}: expected {size} bytes, got {len(data)}")
	return data


def read_at(stream, offset, size, label):
	stream.seek(offset)
	return read_exact(stream, size, label)


@contextmanager
def atomic_output(source, destination):
	destination = Path(destination)
	try:
		dest_stat = destination.stat()
	except FileNotFoundError:
		pass
	else:
		if os.path.samestat(os.fstat(source.fileno()), dest_stat):
			raise ValueError("Input and output refer to the same file")

	temporary = tempfile.NamedTemporaryFile(
		mode="w+b", prefix=".cisoplus-", dir=destination.parent, delete=False
	)
	try:
		with temporary:
			yield temporary
		os.replace(temporary.name, destination)
	finally:
		Path(temporary.name).unlink(missing_ok=True)


def report_progress(done, total, enabled):
	if not enabled:
		return
	step = max(1, ceil_div(total, 100))
	if done == total or done % step == 0:
		percent = 100 * done // total if total else 100
		print(
			f"\r{percent:3d}%",
			end="\n" if done == total else "",
			file=sys.stderr,
			flush=True,
		)


# ISO-9660 primary-volume reader. It takes an open, seekable binary file.

@dataclass(frozen=True)
class Entry:
	name: str
	offset: int
	size: int
	directory: bool


def both_endian(data, offset, width):
	little = int.from_bytes(data[offset:offset + width], "little")
	big = int.from_bytes(data[offset + width:offset + 2 * width], "big")
	if little != big:
		raise FormatError("ISO-9660 record has mismatched byte-order fields")
	return little

class ISO9660:
	def __init__(self, stream):
		self.stream = stream
		self.image_size = os.fstat(stream.fileno()).st_size

		for sector in range(16, self.image_size // SECTOR):
			data = read_at(stream, sector * SECTOR, SECTOR, "volume descriptor")
			if data[1:7] != b"CD001\x01":
				raise FormatError("Expected an ISO-9660 volume descriptor")
			if data[0] == 255:
				break
			if data[0] == 1:
				if both_endian(data, 128, 2) != SECTOR:
					raise FormatError("ISO scan requires 2048-byte logical blocks")
				self.volume_size = both_endian(data, 80, 4) * SECTOR
				if not (sector + 1) * SECTOR <= self.volume_size <= self.image_size:
					raise FormatError("Invalid or truncated ISO-9660 volume")
				self.root = self._record(data[156:156 + data[156]])
				if not self.root.directory or self.root.name != "\x00":
					raise FormatError("Invalid ISO-9660 root directory")
				return

		raise FormatError("No ISO-9660 primary volume descriptor found")

	def _record(self, record):
		if len(record) < 34 or record[0] != len(record):
			raise FormatError("Invalid ISO-9660 directory record length")

		name_length = record[32]
		minimum = 33 + name_length + (name_length % 2 == 0)
		if not name_length or minimum > len(record):
			raise FormatError("Invalid ISO-9660 file identifier")

		flags = record[25]
		if flags & 0x80 or record[26] or record[27]:
			raise FormatError("ISO scan does not support multi-extent or interleaved files")

		offset = (both_endian(record, 2, 4) + record[1]) * SECTOR
		size = both_endian(record, 10, 4)

		name = record[33:33 + name_length].decode("latin-1")
		base, separator, version = name.rpartition(";")
		if separator and version.isascii() and version.isdecimal():
			name = base

		directory = bool(flags & 2)
		if directory and not size:
			raise FormatError("Empty ISO-9660 directory extent")

		# Directories must fit in the declared volume. Regular files can
		# extend into trailing sectors, but never past the actual image.
		limit = self.volume_size if directory else self.image_size
		end = offset + size
		if end > limit:
			boundary = "declared volume" if directory else "image file"
			raise FormatError(
				f"ISO-9660 entry {name!r}: byte range [{offset}, {end}) "
				f"exceeds the {boundary} size ({limit} bytes)"
			)

		return Entry(name, offset, size, directory)

	def _children(self, entry):
		if not entry.directory:
			raise NotADirectoryError(entry.name)

		end = entry.offset + entry.size
		for offset in range(entry.offset, end, SECTOR):
			data = read_at(
				self.stream, offset, min(SECTOR, end - offset), "directory sector"
			)
			position = 0
			while position < len(data):
				length = data[position]
				if length == 0:
					break  # Padding: the next record starts in the next sector.
				child = self._record(data[position:position + length])
				position += length
				if child.name not in ("\x00", "\x01"):
					yield child

	def entries(self):
		"""Yield (absolute ISO path, directory record) pairs."""
		seen = {self.root.offset}
		stack = [("", iter(self._children(self.root)))]
		while stack:
			parent, children = stack[-1]
			child = next(children, None)
			if child is None:
				stack.pop()
				continue

			path = f"{parent}/{child.name}"
			yield path, child
			if child.directory:
				if child.offset in seen:
					raise FormatError(f"Repeated directory extent: {path}")
				seen.add(child.offset)
				stack.append((path, iter(self._children(child))))

	def tree(self, get_files=True):
		for path, entry in self.entries():
			if get_files or entry.directory:
				yield path

	def _find(self, path):
		entry = self.root
		for part in filter(None, path.split("/")):
			entry = next(
				(child for child in self._children(entry) if child.name == part),
				None,
			)
			if entry is None:
				raise FileNotFoundError(path)
		return entry

	def get_file_pos(self, path):
		entry = self._find(path)
		return entry.offset // SECTOR, entry.size

	def get_file(self, path):
		entry = self._find(path)
		if entry.directory:
			raise IsADirectoryError(path)
		return read_at(self.stream, entry.offset, entry.size, path)


def scan_iso(stream, store_media, zero_updates):
	iso = ISO9660(stream)
	store, zero = [], []

	for path, entry in iso.entries():
		if entry.directory or not entry.size:
			continue

		start = entry.offset // SECTOR
		if zero_updates and path.upper() in UPDATE_FILES:
			# The relaxed read limit must not authorize zeroing sectors.
			if entry.offset + entry.size > iso.volume_size:
				raise FormatError(
					f"Refusing to zero {path!r}: extent exceeds the declared ISO-9660 volume"
				)
			end = start + entry.size // SECTOR
			if start < end:
				zero.append((start, end))
		elif store_media:
			signature = read_at(stream, entry.offset, min(8, entry.size), path)
			if signature.startswith((b"PSMF", b"RIFF", b"\x89PNG\r\n\x1a\n")):
				store.append((start, start + ceil_div(entry.size, SECTOR)))

	return store, zero

def range_checker(ranges):
	"""Test membership as block numbers increase, without a per-block map."""
	pending = iter(sorted(ranges))
	current = next(pending, None)

	def contains(block):
		nonlocal current
		while current is not None and block >= current[1]:
			current = next(pending, None)
		return current is not None and current[0] <= block

	return contains


# CISO v1 reader and writer.

def choose_alignment(total, table_end):
	full, tail = divmod(total, SECTOR)
	for shift in range(SECTOR.bit_length()):
		unit = 1 << shift
		# Reserve enough offset space even if every block must be stored raw.
		worst_end = ceil_div(table_end, unit)
		worst_end += full * ceil_div(SECTOR, unit) + ceil_div(tail, unit)
		if worst_end <= OFFSET_MASK:
			return shift
	raise ValueError("Input is too large for the CISO v1 block index")


def compress_iso(source, destination, level=6, *, threshold=DEFAULT_THRESHOLD,
				 store_media=False, zero_updates=False, progress=False):
	if not 0 <= level <= 9:
		raise ValueError("Compression level must be between 0 and 9")
	if not 0.0 <= threshold <= 1.0:
		raise ValueError("Compression threshold must be between 0.0 and 1.0")

	with open(source, "rb") as src:
		total = os.fstat(src.fileno()).st_size
		blocks = ceil_div(total, SECTOR)
		table_end = HEADER.size + (blocks + 1) * INDEX.size
		shift = choose_alignment(total, table_end)
		unit = 1 << shift

		store, zero = scan_iso(src, store_media, zero_updates) if (
			store_media or zero_updates
		) else ([], [])
		store_block = range_checker(store)
		zero_block = range_checker(zero)

		src.seek(0)
		with atomic_output(src, destination) as dst, \
				tempfile.SpooledTemporaryFile(max_size=1 << 20) as index:
			dst.write(HEADER.pack(b"CISO", HEADER.size, total, SECTOR, 1, shift))
			dst.seek(table_end)
			position = table_end
			zeros = bytes(SECTOR)
			remaining = total

			for block in range(blocks):
				padding = -position % unit
				if padding:
					dst.write(zeros[:padding])
					position += padding

				size = min(remaining, SECTOR)
				raw = read_exact(src, size, f"input block {block}")
				remaining -= size
				if zero and zero_block(block):
					raw = zeros[:size]

				entry = position >> shift
				payload = raw
				plain = True

				if level and threshold > 0 and not (store and store_block(block)):
					candidate = zlib.compress(raw, level, wbits=DEFLATE_WINDOW)
					candidate_size = len(candidate)
					if (
						candidate_size <= size * threshold
						and ceil_div(candidate_size, unit) < ceil_div(size, unit)
					):
						payload = candidate
						plain = False

				index.write(INDEX.pack(entry | PLAIN if plain else entry))
				dst.write(payload)
				position += len(payload)
				report_progress(block + 1, blocks, progress)

			if src.read(1):
				raise ValueError("Input grew during compression")

			padding = -position % unit
			if padding:
				dst.write(zeros[:padding])
				position += padding

			index.write(INDEX.pack(position >> shift))
			index.seek(0)
			dst.seek(HEADER.size)
			shutil.copyfileobj(index, dst)

	if not blocks:
		report_progress(0, 0, progress)


def index_entries(stream, offset, count):
	while count:
		batch = min(count, INDEX_BATCH)
		data = read_at(stream, offset, batch * INDEX.size, "CISO index")
		for (entry,) in INDEX.iter_unpack(data):
			yield entry
		offset += len(data)
		count -= batch


def inflate_block(stream, span, expected, block_size, block):
	decoder = zlib.decompressobj(DEFLATE_WINDOW)
	output = bytearray()

	while span and not decoder.eof:
		chunk = read_exact(stream, min(span, 65_536), f"CISO block {block}")
		span -= len(chunk)
		output.extend(decoder.decompress(chunk, block_size + 1 - len(output)))
		if len(output) > block_size:
			raise FormatError(f"CISO block {block} expands beyond its block size")

	# Some writers pad the final block before compressing it.
	if not decoder.eof or len(output) not in (expected, block_size):
		raise FormatError(f"CISO block {block} is incomplete or has the wrong size")
	if len(output) > expected:
		del output[expected:]
	return output


def decompress_cso(source, destination, *, progress=False):
	with open(source, "rb") as src:
		file_size = os.fstat(src.fileno()).st_size
		magic, index_start, total, block_size, version, shift = HEADER.unpack(
			read_exact(src, HEADER.size, "CISO header")
		)

		if magic != b"CISO" or version != 1:
			raise FormatError("Expected a CISO version 1 file")
		if not 1 <= block_size <= MAX_READ_BLOCK or shift > 31:
			raise FormatError("Unsupported CISO block size or alignment")

		index_start = index_start or HEADER.size  # Legacy zero-size header field.
		blocks = ceil_div(total, block_size)
		table_end = index_start + (blocks + 1) * INDEX.size
		if index_start < HEADER.size or table_end > file_size:
			raise FormatError("Invalid or truncated CISO index")

		entries = index_entries(src, index_start, blocks + 1)
		entry = next(entries)
		start = (entry & OFFSET_MASK) << shift
		if not table_end <= start <= file_size:
			raise FormatError("First CISO offset is outside the data area")

		remaining = total
		with atomic_output(src, destination) as dst:
			for block, next_entry in enumerate(entries):
				end = (next_entry & OFFSET_MASK) << shift
				if not start < end <= file_size:
					raise FormatError(f"Invalid offsets for CISO block {block}")

				expected = min(remaining, block_size)
				src.seek(start)
				if entry & PLAIN:
					if end - start < expected:
						raise FormatError(f"Stored CISO block {block} is too short")
					data = read_exact(src, expected, f"stored CISO block {block}")
				else:
					data = inflate_block(src, end - start, expected, block_size, block)

				dst.write(data)
				remaining -= expected
				entry, start = next_entry, end
				report_progress(block + 1, blocks, progress)

	if not blocks:
		report_progress(0, 0, progress)


def main():
	parser = argparse.ArgumentParser(
		description="Compress or decompress CISO v1 images."
	)
	parser.add_argument("input")
	parser.add_argument(
		"output",
		nargs="?",
		help="output path (default: next to the input, with a .cso or .iso suffix)",
	)
	parser.add_argument("-d", "--decompress", action="store_true")
	parser.add_argument(
		"-l", "--level", type=int, choices=range(10),
		help="compression level, 0–9 (default: 6; 0 stores raw blocks)",
	)
	parser.add_argument(
		"--threshold", type=float,
		help=f"maximum compressed-to-raw block size ratio, 0–1 "
			 f"(default: {DEFAULT_THRESHOLD}; 0 stores raw blocks)",
	)
	parser.add_argument("--store-media", action="store_true")
	parser.add_argument("--zero-updates", action="store_true",
						help="LOSSY: zero whole sectors of PSP update files")
	parser.add_argument("-q", "--quiet", action="store_true")
	args = parser.parse_args()

	if args.decompress and (
		args.level is not None or args.threshold is not None
		or args.store_media or args.zero_updates
	):
		parser.error(
			"--level, --threshold, --store-media and --zero-updates "
			"are compression options"
		)

	progress = not args.quiet and sys.stderr.isatty()

	try:
		output = args.output
		if output is None:
			suffix = ".iso" if args.decompress else ".cso"
			output = Path(args.input).with_suffix(suffix)

		if args.decompress:
			decompress_cso(args.input, output, progress=progress)
		else:
			compress_iso(
				args.input,
				output,
				level=6 if args.level is None else args.level,
				threshold=DEFAULT_THRESHOLD if args.threshold is None else args.threshold,
				store_media=args.store_media,
				zero_updates=args.zero_updates,
				progress=progress,
			)
	except (OSError, ValueError, zlib.error) as exc:
		if progress:
			print(file=sys.stderr)
		print(f"cisoplus: {exc}", file=sys.stderr)
		return 1

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
