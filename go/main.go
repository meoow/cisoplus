package main

import (
	"bufio"
	"bytes"
	"compress/flate"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
)

const (
	sector             = 2048
	headerSize         = 24
	plainFlag          = uint32(0x80000000)
	offsetMask         = plainFlag - 1
	maxReadBlock       = 1 << 20
	bufferSize         = 64 << 10
	decodeBufferBudget = 64 << 20
	defaultThreshold   = 0.75
	maxThreads         = 256
)

var le = binary.LittleEndian

func ceilDiv(n, d uint64) uint64 {
	if n == 0 {
		return 0
	}
	return 1 + (n-1)/d
}

func readAt(r io.ReaderAt, p []byte, offset uint64, label string) error {
	n, err := r.ReadAt(p, int64(offset))
	if n != len(p) {
		if err == nil {
			err = io.ErrUnexpectedEOF
		}
		return fmt.Errorf("reading %s: got %d of %d bytes: %w", label, n, len(p), err)
	}
	return nil
}

// Keep the destination unchanged until processing and all writes succeed.
func replaceOutput(src *os.File, destination string, write func(*os.File) error) error {
	if dstInfo, err := os.Stat(destination); err == nil {
		srcInfo, err := src.Stat()
		if err != nil {
			return err
		}
		if os.SameFile(srcInfo, dstInfo) {
			return errors.New("input and output refer to the same file")
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}

	tmp, err := os.CreateTemp(filepath.Dir(destination), ".cisoplus-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()

	if err := write(tmp); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), destination)
}

func reportProgress(done, total uint64, enabled bool) {
	if !enabled {
		return
	}
	if done == total {
		fmt.Fprint(os.Stderr, "\r100%\n")
	} else if done%max(uint64(1), ceilDiv(total, 100)) == 0 {
		pct := min(99, int(100*float64(done)/float64(total)))
		fmt.Fprintf(os.Stderr, "\r%3d%%", pct)
	}
}

// Prepare and write run in block order on the caller's goroutine.
// Each worker gets its own codec. Slots are reused only after writing.
func processBlocks[T any](
	count uint64,
	workers int,
	prepare func(uint64, *T) error,
	newWorker func() func(*T) error,
	write func(uint64, *T) error,
) error {
	if count == 0 {
		return nil
	}
	workers = int(min(uint64(workers), count))
	if workers == 1 {
		work := newWorker()
		var task T
		for block := uint64(0); block < count; block++ {
			if err := prepare(block, &task); err != nil {
				return fmt.Errorf("block %d: %w", block, err)
			}
			if err := work(&task); err != nil {
				return fmt.Errorf("block %d: %w", block, err)
			}
			if err := write(block, &task); err != nil {
				return err
			}
		}
		return nil
	}

	type slot struct {
		task T
		done chan error
	}

	window := min(uint64(2*workers), count)
	slots := make([]slot, int(window))
	jobs := make(chan *slot, len(slots))
	var pool sync.WaitGroup
	pool.Add(workers)

	for i := 0; i < workers; i++ {
		go func() {
			defer pool.Done()
			work := newWorker()
			for s := range jobs {
				s.done <- work(&s.task)
			}
		}()
	}
	defer func() {
		close(jobs)
		pool.Wait()
	}()

	submit := func(block uint64, s *slot) error {
		if err := prepare(block, &s.task); err != nil {
			return fmt.Errorf("block %d: %w", block, err)
		}
		jobs <- s
		return nil
	}

	for i := range slots {
		// One result per slot; workers can finish even after an output error.
		slots[i].done = make(chan error, 1)
		if err := submit(uint64(i), &slots[i]); err != nil {
			return err
		}
	}

	next := window
	for block := uint64(0); block < count; block++ {
		s := &slots[block%window]
		if err := <-s.done; err != nil {
			return fmt.Errorf("block %d: %w", block, err)
		}
		if err := write(block, &s.task); err != nil {
			return err
		}
		if next < count {
			if err := submit(next, s); err != nil {
				return err
			}
			next++
		}
	}
	return nil
}

// ISO-9660 primary-volume reader.

type isoEntry struct {
	name         string
	offset, size uint64
	directory    bool
}

/*type iso9660 struct {
	r          io.ReaderAt
	volumeSize uint64
	root       isoEntry
}*/

type iso9660 struct {
	r          io.ReaderAt
	volumeSize uint64
	imageSize  uint64
	root       isoEntry
}


func bothEndian(p []byte, offset, width int) (uint64, error) {
	var little, big uint64
	if width == 2 {
		little = uint64(le.Uint16(p[offset:]))
		big = uint64(binary.BigEndian.Uint16(p[offset+2:]))
	} else {
		little = uint64(le.Uint32(p[offset:]))
		big = uint64(binary.BigEndian.Uint32(p[offset+4:]))
	}
	if little != big {
		return 0, errors.New("ISO-9660 record has mismatched byte-order fields")
	}
	return little, nil
}

func openISO(r io.ReaderAt, imageSize uint64) (*iso9660, error) {
	var p [sector]byte
	for block := uint64(16); block < imageSize/sector; block++ {
		if err := readAt(r, p[:], block*sector, "volume descriptor"); err != nil {
			return nil, err
		}
		if string(p[1:7]) != "CD001\x01" {
			return nil, errors.New("expected an ISO-9660 volume descriptor")
		}
		if p[0] == 255 {
			break
		}
		if p[0] != 1 {
			continue
		}

		blockSize, err := bothEndian(p[:], 128, 2)
		if err != nil {
			return nil, err
		}
		if blockSize != sector {
			return nil, errors.New("ISO scan requires 2048-byte logical blocks")
		}
		volumeBlocks, err := bothEndian(p[:], 80, 4)
		if err != nil {
			return nil, err
		}
		volumeSize := volumeBlocks * sector
		if volumeSize < (block+1)*sector || volumeSize > imageSize {
			return nil, errors.New("invalid or truncated ISO-9660 volume")
		}

		//iso := &iso9660{r: r, volumeSize: volumeSize}
		iso := &iso9660{r: r, volumeSize: volumeSize, imageSize: imageSize}

		iso.root, err = iso.record(p[156 : 156+int(p[156])])
		if err != nil {
			return nil, err
		}
		if !iso.root.directory || iso.root.name != "\x00" {
			return nil, errors.New("invalid ISO-9660 root directory")
		}
		return iso, nil
	}
	return nil, errors.New("no ISO-9660 primary volume descriptor found")
}

func (iso *iso9660) record(p []byte) (isoEntry, error) {
	if len(p) < 34 || int(p[0]) != len(p) {
		return isoEntry{}, errors.New("invalid ISO-9660 directory record length")
	}
	nameLen := int(p[32])
	if nameLen == 0 || 33+nameLen+(1-nameLen%2) > len(p) {
		return isoEntry{}, errors.New("invalid ISO-9660 file identifier")
	}
	if p[25]&0x80 != 0 || p[26] != 0 || p[27] != 0 {
		return isoEntry{}, errors.New("ISO scan does not support multi-extent or interleaved files")
	}

	extent, err := bothEndian(p, 2, 4)
	if err != nil {
		return isoEntry{}, err
	}
	size, err := bothEndian(p, 10, 4)
	if err != nil {
		return isoEntry{}, err
	}
	offset := (extent + uint64(p[1])) * sector
	/*if offset+size > iso.volumeSize {
		return isoEntry{}, errors.New("ISO-9660 extent lies outside the volume")
	}*/
	// Directories must fit within the declared volume. Regular file data
	// may extend into trailing sectors that are present in the image.
	limit := iso.imageSize
	if p[25]&2 != 0 {
		limit = iso.volumeSize
	}
	if end := offset + size; end > limit {
		return isoEntry{}, fmt.Errorf(
			"ISO-9660 entry %q: byte range [%d,%d) exceeds limit %d",
			p[33:33+nameLen], offset, end, limit,
		)
	}

	runes := make([]rune, nameLen)
	for i, b := range p[33 : 33+nameLen] {
		runes[i] = rune(b)
	}
	name := string(runes)
	if i := strings.LastIndexByte(name, ';'); i >= 0 {
		version := name[i+1:]
		if version != "" && strings.Trim(version, "0123456789") == "" {
			name = name[:i]
		}
	}

	dir := p[25]&2 != 0
	if dir && size == 0 {
		return isoEntry{}, errors.New("empty ISO-9660 directory extent")
	}
	return isoEntry{name: name, offset: offset, size: size, directory: dir}, nil
}

type dirReader struct {
	iso         *iso9660
	offset, end uint64
	pos, used   int
	buf         [sector]byte
}

func (iso *iso9660) children(e isoEntry) *dirReader {
	return &dirReader{iso: iso, offset: e.offset, end: e.offset + e.size}
}

func (d *dirReader) next() (isoEntry, error) {
	for {
		if d.pos == d.used {
			if d.offset == d.end {
				return isoEntry{}, io.EOF
			}
			n := int(min(uint64(sector), d.end-d.offset))
			if err := readAt(d.iso.r, d.buf[:n], d.offset, "directory sector"); err != nil {
				return isoEntry{}, err
			}
			d.offset += uint64(n)
			d.pos, d.used = 0, n
		}

		n := int(d.buf[d.pos])
		if n == 0 {
			d.pos = d.used
			continue
		}
		if n > d.used-d.pos {
			return isoEntry{}, errors.New("ISO-9660 directory record crosses a sector boundary")
		}
		e, err := d.iso.record(d.buf[d.pos : d.pos+n])
		if err != nil {
			return isoEntry{}, err
		}
		d.pos += n
		if e.name != "\x00" && e.name != "\x01" {
			return e, nil
		}
	}
}

func (iso *iso9660) walk(visit func(string, isoEntry) error) error {
	type frame struct {
		path string
		dir  *dirReader
	}
	stack := []frame{{dir: iso.children(iso.root)}}
	seen := map[uint64]bool{iso.root.offset: true}

	for len(stack) > 0 {
		top := stack[len(stack)-1]
		e, err := top.dir.next()
		if err == io.EOF {
			stack = stack[:len(stack)-1]
			continue
		}
		if err != nil {
			return err
		}

		path := top.path + "/" + e.name
		if err := visit(path, e); err != nil {
			return err
		}
		if e.directory {
			if seen[e.offset] {
				return fmt.Errorf("repeated directory extent: %s", path)
			}
			seen[e.offset] = true
			stack = append(stack, frame{path: path, dir: iso.children(e)})
		}
	}
	return nil
}

func (iso *iso9660) tree(includeFiles bool) ([]string, error) {
	var paths []string
	err := iso.walk(func(path string, e isoEntry) error {
		if includeFiles || e.directory {
			paths = append(paths, path)
		}
		return nil
	})
	return paths, err
}

func (iso *iso9660) find(path string) (isoEntry, error) {
	e := iso.root
	for _, part := range strings.Split(path, "/") {
		if part == "" {
			continue
		}
		if !e.directory {
			return isoEntry{}, fmt.Errorf("%q is not a directory", e.name)
		}
		d := iso.children(e)
		for {
			child, err := d.next()
			if err == io.EOF {
				return isoEntry{}, fmt.Errorf("%s: %w", path, os.ErrNotExist)
			}
			if err != nil {
				return isoEntry{}, err
			}
			if child.name == part {
				e = child
				break
			}
		}
	}
	return e, nil
}

func (iso *iso9660) getFilePos(path string) (block, size uint64, err error) {
	e, err := iso.find(path)
	return e.offset / sector, e.size, err
}

func (iso *iso9660) getFile(path string) ([]byte, error) {
	e, err := iso.find(path)
	if err != nil {
		return nil, err
	}
	if e.directory {
		return nil, fmt.Errorf("%q is a directory", path)
	}
	if e.size > uint64(^uint(0)>>1) {
		return nil, errors.New("ISO file is too large to load into memory")
	}
	data := make([]byte, int(e.size))
	if err := readAt(iso.r, data, e.offset, path); err != nil {
		return nil, err
	}
	return data, nil
}

type blockRange struct{ start, end uint64 }

func scanISO(src io.ReaderAt, size uint64, storeMedia, zeroUpdates bool) (store, zero []blockRange, err error) {
	iso, err := openISO(src, size)
	if err != nil {
		return nil, nil, err
	}
	err = iso.walk(func(path string, e isoEntry) error {
		if e.directory || e.size == 0 {
			return nil
		}
		start := e.offset / sector
		if zeroUpdates {
			switch strings.ToUpper(path) {
			/*case "/PSP_GAME/SYSDIR/UPDATE/DATA.BIN", "/PSP_GAME/SYSDIR/UPDATE/EBOOT.BIN":
				if whole := e.size / sector; whole > 0 {
					zero = append(zero, blockRange{start, start + whole})
				}
				return nil */
			case "/PSP_GAME/SYSDIR/UPDATE/DATA.BIN", "/PSP_GAME/SYSDIR/UPDATE/EBOOT.BIN":
				if e.offset+e.size > iso.volumeSize {
					return fmt.Errorf("refusing to zero %q: extent exceeds the declared ISO-9660 volume", path)
				}
				if whole := e.size / sector; whole > 0 {
					zero = append(zero, blockRange{start, start + whole})
				}
				return nil

			}
		}
		if storeMedia {
			var signature [8]byte
			p := signature[:min(uint64(len(signature)), e.size)]
			if err := readAt(src, p, e.offset, path); err != nil {
				return err
			}
			if bytes.HasPrefix(p, []byte("PSMF")) ||
				bytes.HasPrefix(p, []byte("RIFF")) ||
				bytes.HasPrefix(p, []byte("\x89PNG\r\n\x1a\n")) {
				store = append(store, blockRange{start, start + ceilDiv(e.size, sector)})
			}
		}
		return nil
	})
	return store, zero, err
}

// The caller checks block numbers in ascending order.
func rangeChecker(ranges []blockRange) func(uint64) bool {
	sort.Slice(ranges, func(i, j int) bool { return ranges[i].start < ranges[j].start })
	return func(block uint64) bool {
		for len(ranges) > 0 && block >= ranges[0].end {
			ranges = ranges[1:]
		}
		return len(ranges) > 0 && block >= ranges[0].start
	}
}

// CISO v1 writer and reader.

func chooseAlignment(total, tableEnd uint64) (uint8, error) {
	full, tail := total/sector, total%sector
	for shift := uint8(0); shift <= 11; shift++ {
		unit := uint64(1) << shift
		worstEnd := ceilDiv(tableEnd, unit) +
			full*ceilDiv(sector, unit) + ceilDiv(tail, unit)
		if worstEnd <= uint64(offsetMask) {
			return shift, nil
		}
	}
	return 0, errors.New("input is too large for the CISO v1 block index")
}

func compressISO(source, destination string, level int, threshold float64, threads int, storeMedia, zeroUpdates, progress bool) error {
	if level < 0 || level > 9 {
		return errors.New("compression level must be between 0 and 9")
	}
	if !(threshold >= 0 && threshold <= 1) {
		return errors.New("compression threshold must be between 0 and 1")
	}

	src, err := os.Open(source)
	if err != nil {
		return err
	}
	defer src.Close()

	info, err := src.Stat()
	if err != nil {
		return err
	}
	total := uint64(info.Size())
	blocks := ceilDiv(total, sector)
	tableEnd := headerSize + (blocks+1)*4
	shift, err := chooseAlignment(total, tableEnd)
	if err != nil {
		return err
	}
	unit := uint64(1) << shift

	var store, zero []blockRange
	if storeMedia || zeroUpdates {
		store, zero, err = scanISO(src, total, storeMedia, zeroUpdates)
		if err != nil {
			return err
		}
	}
	storeBlock, zeroBlock := rangeChecker(store), rangeChecker(zero)
	input := bufio.NewReaderSize(src, bufferSize)

	compress := level > 0 && threshold > 0
	if !compress {
		threads = 1 // No DEFLATE work to distribute.
	}

	return replaceOutput(src, destination, func(dst *os.File) error {
		var header [headerSize]byte
		copy(header[:], "CISO")
		le.PutUint32(header[4:], headerSize)
		le.PutUint64(header[8:], total)
		le.PutUint32(header[16:], sector)
		header[20], header[21] = 1, shift
		if _, err := dst.Write(header[:]); err != nil {
			return err
		}
		if _, err := dst.Seek(int64(tableEnd), io.SeekStart); err != nil {
			return err
		}

		// Index writes use WriteAt without moving the payload cursor.
		index := bufio.NewWriterSize(io.NewOffsetWriter(dst, headerSize), bufferSize)
		output := bufio.NewWriterSize(dst, bufferSize)
		var word [4]byte
		putEntry := func(entry uint32) error {
			le.PutUint32(word[:], entry)
			_, err := index.Write(word[:])
			return err
		}

		var zeros [sector]byte
		position, remaining := tableEnd, total
		pad := func() error {
			n := (unit - position%unit) % unit
			if n != 0 {
				if _, err := output.Write(zeros[:n]); err != nil {
					return err
				}
				position += n
			}
			return nil
		}

		type task struct {
			raw        [sector]byte
			size       int
			tryDeflate bool
			useDeflate bool
			packed     bytes.Buffer
		}

		prepare := func(block uint64, t *task) error {
			t.size = int(min(remaining, uint64(sector)))
			data := t.raw[:t.size]
			if _, err := io.ReadFull(input, data); err != nil {
				return fmt.Errorf("reading input: %w", err)
			}
			remaining -= uint64(t.size)
			if zeroBlock(block) {
				clear(data)
			}
			t.tryDeflate = compress && !storeBlock(block)
			return nil
		}

		newWorker := func() func(*task) error {
			var encoder *flate.Writer
			return func(t *task) error {
				t.useDeflate = false
				if !t.tryDeflate {
					return nil
				}

				t.packed.Reset()
				if encoder == nil {
					var err error
					encoder, err = flate.NewWriter(&t.packed, level)
					if err != nil {
						return err
					}
				} else {
					encoder.Reset(&t.packed)
				}
				if _, err := encoder.Write(t.raw[:t.size]); err != nil {
					return err
				}
				if err := encoder.Close(); err != nil {
					return err
				}

				n, size := uint64(t.packed.Len()), uint64(t.size)
				t.useDeflate = float64(n) <= float64(size)*threshold &&
					ceilDiv(n, unit) < ceilDiv(size, unit)
				return nil
			}
		}

		write := func(block uint64, t *task) error {
			if err := pad(); err != nil {
				return err
			}
			entry := uint32(position >> shift)
			payload := t.raw[:t.size]
			if t.useDeflate {
				payload = t.packed.Bytes()
			} else {
				entry |= plainFlag
			}

			if err := putEntry(entry); err != nil {
				return err
			}
			if _, err := output.Write(payload); err != nil {
				return err
			}
			position += uint64(len(payload))
			reportProgress(block+1, blocks, progress)
			return nil
		}

		if err := processBlocks(blocks, threads, prepare, newWorker, write); err != nil {
			return err
		}
		if _, err := input.ReadByte(); err == nil {
			return errors.New("input grew during compression")
		} else if err != io.EOF {
			return err
		}
		if err := pad(); err != nil {
			return err
		}
		if err := putEntry(uint32(position >> shift)); err != nil {
			return err
		}
		if err := index.Flush(); err != nil {
			return err
		}
		if err := output.Flush(); err != nil {
			return err
		}
		if blocks == 0 {
			reportProgress(0, 0, progress)
		}
		return nil
	})
}

// The extra byte detects expansion beyond the declared block size.
func inflateBlock(decoder io.Reader, out []byte, expected int) error {
	n := 0
	for {
		got, err := decoder.Read(out[n:])
		n += got
		if n == len(out) {
			return errors.New("expands beyond its block size")
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	if n != expected && n != len(out)-1 {
		return errors.New("has the wrong decompressed size")
	}
	return nil
}

func decompressCSO(source, destination string, threads int, progress bool) error {
	src, err := os.Open(source)
	if err != nil {
		return err
	}
	defer src.Close()

	info, err := src.Stat()
	if err != nil {
		return err
	}
	fileSize := uint64(info.Size())

	var header [headerSize]byte
	if err := readAt(src, header[:], 0, "CISO header"); err != nil {
		return err
	}
	if string(header[:4]) != "CISO" || header[20] != 1 {
		return errors.New("expected a CISO version 1 file")
	}

	indexStart := uint64(le.Uint32(header[4:]))
	total := le.Uint64(header[8:])
	blockSize := uint64(le.Uint32(header[16:]))
	shift := header[21]
	if blockSize == 0 || blockSize > maxReadBlock || shift > 31 {
		return errors.New("unsupported CISO block size or alignment")
	}
	if indexStart == 0 {
		indexStart = headerSize
	}

	blocks := ceilDiv(total, blockSize)
	if indexStart < headerSize || indexStart > fileSize ||
		blocks >= (fileSize-indexStart)/4 {
		return errors.New("invalid or truncated CISO index")
	}
	tableSize := (blocks + 1) * 4
	tableEnd := indexStart + tableSize
	index := bufio.NewReaderSize(
		io.NewSectionReader(src, int64(indexStart), int64(tableSize)), bufferSize,
	)
	var word [4]byte
	nextEntry := func() (uint32, error) {
		if _, err := io.ReadFull(index, word[:]); err != nil {
			return 0, fmt.Errorf("reading CISO index: %w", err)
		}
		return le.Uint32(word[:]), nil
	}

	entry, err := nextEntry()
	if err != nil {
		return err
	}
	start := uint64(entry&offsetMask) << shift
	if start < tableEnd || start > fileSize {
		return errors.New("first CISO offset is outside the data area")
	}

	// Large declared block sizes reduce the number of in-flight buffers.
	decodedSize := int(blockSize) + 1
	threads = min(threads, max(1, decodeBufferBudget/(2*decodedSize)))

	return replaceOutput(src, destination, func(dst *os.File) error {
		output := bufio.NewWriterSize(dst, bufferSize)
		remaining := total

		type task struct {
			start, end uint64
			expected   int
			plain      bool
			data       []byte
		}

		prepare := func(_ uint64, t *task) error {
			next, err := nextEntry()
			if err != nil {
				return err
			}
			end := uint64(next&offsetMask) << shift
			if end <= start || end > fileSize {
				return errors.New("invalid CISO offsets")
			}
			expected := min(remaining, blockSize)
			plain := entry&plainFlag != 0
			if plain && end-start < expected {
				return errors.New("stored CISO block is too short")
			}

			t.start, t.end = start, end
			t.expected, t.plain = int(expected), plain
			remaining -= expected
			entry, start = next, end
			return nil
		}

		newWorker := func() func(*task) error {
			var packed *bufio.Reader
			var decoder io.ReadCloser
			var resetter flate.Resetter
			return func(t *task) error {
				if t.data == nil {
					t.data = make([]byte, decodedSize)
				}
				if t.plain {
					return readAt(src, t.data[:t.expected], t.start, "stored CISO block")
				}

				// SectionReader uses ReadAt, so workers never share a seek position.
				section := io.NewSectionReader(src, int64(t.start), int64(t.end-t.start))
				if decoder == nil {
					packed = bufio.NewReader(section)
					decoder = flate.NewReader(packed)
					resetter = decoder.(flate.Resetter)
				} else {
					packed.Reset(section)
					if err := resetter.Reset(packed, nil); err != nil {
						return err
					}
				}
				err := inflateBlock(decoder, t.data, t.expected)
				closeErr := decoder.Close()
				if err != nil {
					return err
				}
				return closeErr
			}
		}

		write := func(block uint64, t *task) error {
			// A compressed final block may include padding; don't write it.
			if _, err := output.Write(t.data[:t.expected]); err != nil {
				return err
			}
			reportProgress(block+1, blocks, progress)
			return nil
		}

		if err := processBlocks(blocks, threads, prepare, newWorker, write); err != nil {
			return err
		}
		if blocks == 0 {
			reportProgress(0, 0, progress)
		}
		return output.Flush()
	})
}

// Allow options before or after filenames.
func flagArgs(args []string) []string {
	var options, paths []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			paths = append(paths, args[i+1:]...)
			break
		}
		if arg == "-" || !strings.HasPrefix(arg, "-") {
			paths = append(paths, arg)
			continue
		}

		options = append(options, arg)
		switch arg {
		case "-l", "--l", "-level", "--level",
			"-threshold", "--threshold", "-j", "--j", "-threads", "--threads":
			if i+1 == len(args) {
				return options
			}
			i++
			options = append(options, args[i])
		}
	}
	return append(append(options, "--"), paths...)
}

func defaultOutput(source string, decompress bool) string {
	suffix := ".cso"
	if decompress {
		suffix = ".iso"
	}
	ext := filepath.Ext(source)
	if ext == filepath.Base(source) || ext == "." {
		ext = ""
	}
	return strings.TrimSuffix(source, ext) + suffix
}

func run(args []string) int {
	flags := flag.NewFlagSet("cisoplus", flag.ContinueOnError)
	flags.Usage = func() {
		fmt.Fprintln(flags.Output(), "Usage: cisoplus [options] input [output]")
		fmt.Fprintln(flags.Output(), "Default output: next to the input, with a .cso or .iso suffix.")
		flags.PrintDefaults()
	}

	var decompress, storeMedia, zeroUpdates, quiet, levelSet bool
	var threads int
	level := 6
	defaultThreads := min(runtime.GOMAXPROCS(0), 8)

	setLevel := func(s string) error {
		n, err := strconv.Atoi(s)
		if err != nil || n < 0 || n > 9 {
			return errors.New("compression level must be between 0 and 9")
		}
		level, levelSet = n, true
		return nil
	}

	flags.BoolVar(&decompress, "d", false, "decompress a CISO v1 image")
	flags.BoolVar(&decompress, "decompress", false, "same as -d")
	flags.Func("l", "compression level 0–9 (default 6; 0 stores raw blocks)", setLevel)
	flags.Func("level", "same as -l", setLevel)
	threshold := flags.Float64("threshold", defaultThreshold,
		"maximum compressed-to-raw block size ratio, 0–1 (0 stores raw blocks)")
	flags.IntVar(&threads, "j", defaultThreads, "worker count (1–256; 1 runs serially)")
	flags.IntVar(&threads, "threads", defaultThreads, "same as -j")
	flags.BoolVar(&storeMedia, "store-media", false, "store PSMF, RIFF, and PNG sectors uncompressed")
	flags.BoolVar(&zeroUpdates, "zero-updates", false, "LOSSY: zero whole sectors of the two PSP update files")
	flags.BoolVar(&quiet, "q", false, "hide progress")
	flags.BoolVar(&quiet, "quiet", false, "same as -q")

	if err := flags.Parse(flagArgs(args)); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if flags.NArg() < 1 || flags.NArg() > 2 {
		flags.Usage()
		return 2
	}
	if threads < 1 || threads > maxThreads {
		fmt.Fprintf(os.Stderr, "cisoplus: worker count must be between 1 and %d\n", maxThreads)
		return 2
	}

	var thresholdSet bool
	flags.Visit(func(f *flag.Flag) {
		if f.Name == "threshold" {
			thresholdSet = true
		}
	})
	if decompress && (levelSet || thresholdSet || storeMedia || zeroUpdates) {
		fmt.Fprintln(os.Stderr, "cisoplus: --level, --threshold, --store-media and --zero-updates are compression options")
		return 2
	}

	source, destination := flags.Arg(0), flags.Arg(1)
	if flags.NArg() == 1 {
		destination = defaultOutput(source, decompress)
	}

	stderr, statErr := os.Stderr.Stat()
	progress := !quiet && statErr == nil && stderr.Mode()&os.ModeCharDevice != 0

	var err error
	if decompress {
		err = decompressCSO(source, destination, threads, progress)
	} else {
		err = compressISO(source, destination, level, *threshold, threads, storeMedia, zeroUpdates, progress)
	}
	if err != nil {
		if progress {
			fmt.Fprintln(os.Stderr)
		}
		fmt.Fprintf(os.Stderr, "cisoplus: %v\n", err)
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:]))
}
