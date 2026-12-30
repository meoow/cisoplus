# cisoplus

Compress PSP ISO images to **CISO v1 (`.cso`)** and decompress them back to `.iso`. The Python and Go versions support the same image format and compression options. The Go version also supports parallel compression and decompression.

## Requirements

| Version                | Requirements              |
| ---------------------- | ------------------------- |
| Python (`cisoplus.py`) | Python 3.11 or later      |
| Go (`main.go`)         | Go 1.21 or later to build |

Neither version requires third-party packages.

## Quick start

### Python

```sh
# Compress game.iso to game.cso
python cisoplus.py game.iso

# Decompress to a separate file
python cisoplus.py -d game.cso restored.iso
```

### Go

```sh
# Build the executable
go build -o cisoplus main.go

# Compress game.iso to game.cso
./cisoplus game.iso

# Decompress using four workers
./cisoplus -d -j 4 game.cso restored.iso
```

On Windows, build with `go build -o cisoplus.exe main.go` and run `.\cisoplus.exe` from PowerShell.

## Usage

```text
python cisoplus.py [options] input [output]
cisoplus [options] input [output]
```

If you omit the output path, the tool writes next to the input, replacing its extension with `.cso` for compression or `.iso` for decompression. **An existing destination can be overwritten.** Use an explicit output path if you want to keep it. The tool refuses to overwrite the input file itself.

| Option               | Description                                                  |
| -------------------- | ------------------------------------------------------------ |
| `-d`, `--decompress` | Convert a CISO v1 image back to an ISO.                      |
| `-l`, `--level N`    | Compression level from `0` to `9`. Default: `6`. Use `0` to store blocks uncompressed. |
| `--threshold RATIO`  | Maximum compressed-to-original block size ratio, from `0` to `1`. Default: `0.75`. Use `0` to store blocks uncompressed. |
| `--store-media`      | Store detected PSMF, RIFF, and PNG media uncompressed.       |
| `--zero-updates`     | **Lossy.** Zero whole sectors of the two PSP system update files. |
| `-q`, `--quiet`      | Hide progress output.                                        |
| `-j`, `--threads N`  | **Go only.** Set the worker count for compression or decompression. Defaults to up to `8` workers. Use `1` for serial processing. |
| `-h`, `--help`       | Show command-line help.                                      |

`--level`, `--threshold`, `--store-media`, and `--zero-updates` are compression-only options.

## Examples

```sh
# Use level 9 and allow compressed blocks up to 90% of their original size
python cisoplus.py -l 9 --threshold 0.90 game.iso game-high.cso

# Keep recognized media uncompressed and use eight workers
./cisoplus -j 8 --store-media game.iso game-media.cso

# Keep the original ISO and create a separate, lossy copy with update sectors zeroed
./cisoplus --zero-updates game.iso game-no-updates.cso
```

## Notes

- **Compression is lossless unless you use `--zero-updates`.** Decompression cannot recover zeroed sectors, so keep your original ISO if you need an exact copy.
- `--store-media` and `--zero-updates` require a readable ISO-9660 directory tree. If either option fails on an image with unusual or damaged directory metadata, try compressing without it.
- Python and Go may produce different `.cso` bytes from the same ISO. Both produce CISO v1 files and can decompress each other’s output.