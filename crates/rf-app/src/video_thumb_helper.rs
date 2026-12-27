//! The helper process of the video thumbnails: `rustyfiles.exe --thumb-helper` (the file manager's side and the protocol are in
//! `video_thumb`). It decodes a video's first picture on the graphics card and answers with the thumbnail's pixels.
//!
//! WHY ITS OWN PROCESS. The release profile aborts on a panic, and a graphics driver can crash outright: whichever of them happens
//! while a file is decoded ends only this process, and the file manager shows the shell's thumbnail for that file.
//!
//! It also asks the shell for the picture of a folder or a PDF, so that another program's thumbnail provider is loaded here and not into
//! the file manager (issue 5483).
//!
//! WHAT IT CAN DO. Only what its parent asks on stdin, one request after another: read the named file (read only), answer on stdout.
//! It writes no file, opens no window, makes no connection, and logs nothing (stdout is the protocol). Nobody else can talk to it: its
//! stdin and stdout are the anonymous pipes of the process that started it. It still looks at what it is asked: an absolute path of a
//! file (not a device or a pipe) with the extension of a container it reads, of a PDF or of a folder, and a size within limits.
//!
//! LIFETIME. It keeps its GPU device and compiled shaders between requests (the point of a helper over a process per file). It ends
//! when stdin closes or holds a request it cannot read (the reading thread ends the process even while a decode hangs), and after
//! `IDLE_EXIT` with no request.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use rf_win::thumbs::Bgra;
use rustdecoder::VideoDecoder;
use rustdecoder::present::{Colorimetry, Converter, Params, Source};

use crate::video_thumb::Request;

pub const ARG: &str = "--thumb-helper";

/// With no request for this long the helper ends by itself (the file manager closes an idle one sooner; this is for the case it cannot).
const IDLE_EXIT: Duration = Duration::from_secs(5 * 60);
/// A video whose pictures are asked for one after another stays open this long after the last.
const HELD: Duration = Duration::from_secs(2);
/// Decoding on from the picture where a seek can land to the place asked for stops here, and shows how far it got: a clip can have a
/// single such picture, its first.
const SEEK_LIMIT: Duration = Duration::from_millis(200);
/// A thumbnail whose mean brightness (0-255) is below this is a black frame.
const BLACK: f64 = 10.0;
/// Where a video that starts black is looked at instead (0 the start, 1 the end), the first that is not black.
const FURTHER_IN: [f64; 3] = [0.1, 0.25, 0.5];
/// No further place is tried this long after the file was opened: the file manager waits for one answer 5 s at most, then ends the helper.
const FURTHER_LIMIT: Duration = Duration::from_millis(1500);

pub fn is_arg(first: Option<&str>) -> bool {
    first == Some(ARG)
}

/// Runs the helper; the exit code of the process.
pub fn run() -> i32 {
    // The helper's work gives way to the rest (the user, 2026-12-06: "the PC stutters" while a folder of 4K clips got its first
    // thumbnails): its CPU priority goes below normal and each GPU device it uses gets the lowest GPU priority (`low_gpu_priority`).
    // Measured on 207 and 159 cold clips scrolled through (notes/perf-2026-12-06.md): below normal 5.6 s / 4.1 s; Windows' background
    // mode 15.3 s / 8.1 s (it starved for CPU beside other busy programs), so not that one.
    lower_priority();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::Builder::new().name("rf-thumb-helper-in".into()).spawn(move || {
        let mut stdin = std::io::BufReader::new(std::io::stdin());
        loop {
            match crate::video_thumb::read_request(&mut stdin) {
                Ok(Some(req)) => {
                    if tx.send(req).is_err() {
                        return;
                    }
                }
                // the parent is gone (or sent what is no request): end now, also when a decode is hanging
                Ok(None) => std::process::exit(0),
                Err(_) => std::process::exit(1),
            }
        }
    });
    if reader.is_err() {
        return 1;
    }
    let mut out = std::io::stdout().lock();
    let mut converters: HashMap<usize, Converter> = HashMap::new();
    let mut held: Option<Held> = None;
    loop {
        let Request { path, size, place } = match rx.recv_timeout(if held.is_some() { HELD } else { IDLE_EXIT }) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) if held.is_some() => {
                held = None;
                continue;
            }
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => return 0,
        };
        let size = size.clamp(16, 1024);
        let work = || match place {
            Some(place) => frame(&mut converters, &mut held, &path, size, place),
            None if crate::video_thumb::is_for_shell(&path) => rf_win::thumbs::shell_picture_here(&path, size),
            None => make(&mut converters, &path, size),
        };
        let pic = if allowed(&path) { std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or(None) } else { None };
        if crate::video_thumb::write_reply(&mut out, pic.as_ref()).is_err() || out.flush().is_err() {
            return 1;
        }
    }
}

/// What the helper agrees to open: a file (not a device name or a pipe) given by a full path, of a container it reads, or what it asks
/// the shell about.
fn allowed(path: &Path) -> bool {
    let for_shell = crate::video_thumb::is_for_shell(path);
    path.is_absolute()
        && (for_shell || crate::video_thumb::is_video_file(path))
        && !path.to_string_lossy().starts_with(r"\\.\")
        && !path.to_string_lossy().starts_with(r"\\?\GLOBALROOT")
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() || for_shell)
}

/// Matroska element IDs used to read attached cover images without decoding the video.
const EBML_SEGMENT: u32 = 0x1853_8067;
const EBML_ATTACHMENTS: u32 = 0x1941_A469;
const EBML_ATTACHED_FILE: u32 = 0x61A7;
const EBML_FILE_NAME: u32 = 0x466E;
const EBML_FILE_MIME: u32 = 0x4660;
const EBML_FILE_DATA: u32 = 0x465C;
const MAX_COVER_BYTES: u64 = 32 * 1024 * 1024;

/// Reads an EBML variable-length integer. IDs retain their marker; sizes have it stripped.
fn ebml_vint(file: &mut std::fs::File, keep_marker: bool) -> Option<(u64, usize)> {
    use std::io::Read;
    let mut first = [0u8; 1];
    file.read_exact(&mut first).ok()?;
    if first[0] == 0 { return None; }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 8 { return None; }
    let mut value = if keep_marker { first[0] as u64 } else { (first[0] & (0xff >> len)) as u64 };
    for _ in 1..len {
        let mut b = [0u8; 1];
        file.read_exact(&mut b).ok()?;
        value = (value << 8) | u64::from(b[0]);
    }
    Some((value, len))
}

/// Reads one EBML element header at the current file position.
fn ebml_header(file: &mut std::fs::File) -> Option<(u32, Option<u64>, u64)> {
    let (id, id_len) = ebml_vint(file, true)?;
    let (size, size_len) = ebml_vint(file, false)?;
    // All-one size payload means unknown length.
    let bits = 7 * size_len;
    let unknown = bits < 64 && size == ((1u64 << bits) - 1);
    Some((id as u32, (!unknown).then_some(size), (id_len + size_len) as u64))
}

/// Reads an attachment entry with bounded payloads. Image validity is checked by the decoder.
fn read_attached_file(file: &mut std::fs::File, end: u64) -> Option<(String, Vec<u8>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut name = String::new();
    let mut mime = String::new();
    let mut data = None;
    while file.stream_position().ok()? < end {
        let (id, size, _) = ebml_header(file)?;
        let size = size?;
        let start = file.stream_position().ok()?;
        let next = start.checked_add(size)?;
        if next > end { return None; }
        match id {
            EBML_FILE_NAME if size <= 1024 => {
                let mut bytes = vec![0; size as usize];
                file.read_exact(&mut bytes).ok()?;
                name = String::from_utf8_lossy(&bytes).trim_end_matches('\0').to_string();
            }
            EBML_FILE_MIME if size <= 256 => {
                let mut bytes = vec![0; size as usize];
                file.read_exact(&mut bytes).ok()?;
                mime = String::from_utf8_lossy(&bytes).trim_end_matches('\0').to_ascii_lowercase();
            }
            EBML_FILE_DATA if size > 0 && size <= MAX_COVER_BYTES => {
                let mut bytes = vec![0; size as usize];
                file.read_exact(&mut bytes).ok()?;
                data = Some(bytes);
            }
            _ => { file.seek(SeekFrom::Start(next)).ok()?; }
        }
    }
    let leaf = std::path::Path::new(&name).file_name()
        .map(|v| v.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_else(|| "attachment".to_string());
    let bytes = data?;
    let looks_like_image = mime.starts_with("image/")
        || matches!(std::path::Path::new(&leaf).extension().and_then(|v| v.to_str()).unwrap_or("").to_ascii_lowercase().as_str(),
            "jpg" | "jpeg" | "png" | "webp" | "bmp" | "gif" | "tif" | "tiff");
    looks_like_image.then_some((leaf, bytes))
}

/// Finds a JPEG attachment in a Matroska Segment. Clusters are skipped by their declared size; no video payload is read.
fn embedded_mkv_covers(path: &Path) -> Option<Vec<(String, Vec<u8>)>> {
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    // EBML header, then Segment. Refuse malformed or implausibly large metadata scans.
    let (ebml_id, ebml_size, _) = ebml_header(&mut file)?;
    if ebml_id != 0x1A45_DFA3 { return None; }
    let ebml_payload = ebml_size?;
    let after_ebml = file.stream_position().ok()?.checked_add(ebml_payload)?;
    if after_ebml > file_len { return None; }
    file.seek(SeekFrom::Start(after_ebml)).ok()?;
    let (segment_id, segment_size, _) = ebml_header(&mut file)?;
    if segment_id != EBML_SEGMENT { return None; }
    let segment_start = file.stream_position().ok()?;
    let segment_end = segment_start.saturating_add(segment_size.unwrap_or(file_len.saturating_sub(segment_start))).min(file_len);
    let mut covers: Vec<(String, Vec<u8>)> = Vec::new();
    while file.stream_position().ok()? < segment_end {
        let (id, size, _) = ebml_header(&mut file)?;
        let size = size?;
        let start = file.stream_position().ok()?;
        let end = start.checked_add(size)?;
        if end > segment_end { return None; }
        if id == EBML_ATTACHMENTS {
            while file.stream_position().ok()? < end {
                let (child_id, child_size, _) = ebml_header(&mut file)?;
                let child_size = child_size?;
                let child_start = file.stream_position().ok()?;
                let child_end = child_start.checked_add(child_size)?;
                if child_end > end { return None; }
                if child_id == EBML_ATTACHED_FILE && covers.len() < 8 {
                    if let Some((name, bytes)) = read_attached_file(&mut file, child_end) {
                        if !covers.iter().any(|(known, _)| known == &name) {
                            covers.push((name, bytes));
                        }
                    }
                }
                file.seek(SeekFrom::Start(child_end)).ok()?;
            }
        }
        file.seek(SeekFrom::Start(end)).ok()?;
    }
    // Prefer conventional cover names, but also accept other valid image attachments.
    covers.sort_by_key(|(name, _)| match name.as_str() {
        "cover.jpg" | "cover.jpeg" | "cover.png" | "cover.webp" => 0,
        "folder.jpg" | "folder.jpeg" | "folder.png" | "folder.webp" => 1,
        "poster.jpg" | "poster.jpeg" | "poster.png" | "poster.webp" => 2,
        _ => 3,
    });
    Some(covers)
}


const MAX_MP4_METADATA_BYTES: u64 = 64 * 1024 * 1024;

fn mp4_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// Walks ISO BMFF metadata containers and collects image payloads from ilst/covr/data.
fn mp4_ilst_covers(bytes: &[u8], start: usize, end: usize, depth: usize, out: &mut Vec<Vec<u8>>) {
    if depth > 12 || end > bytes.len() || start > end { return; }
    let mut at = start;
    while at.checked_add(8).is_some_and(|v| v <= end) {
        let size32 = match mp4_u32(bytes, at) { Some(v) => v, None => return };
        let kind = match bytes.get(at + 4..at + 8) { Some(v) => v, None => return };
        let header = if size32 == 1 { 16usize } else { 8usize };
        let size = if size32 == 1 {
            let Some(raw) = bytes.get(at + 8..at + 16) else { return };
            let Ok(raw) = <[u8; 8]>::try_from(raw) else { return };
            let Ok(n) = usize::try_from(u64::from_be_bytes(raw)) else { return };
            n
        } else if size32 == 0 { end - at } else { size32 as usize };
        if size < header { return; }
        let Some(atom_end) = at.checked_add(size) else { return };
        if atom_end > end { return; }
        let payload = at + header;
        if kind == b"covr" {
            let mut child = payload;
            while child.checked_add(8).is_some_and(|v| v <= atom_end) {
                let child_size = match mp4_u32(bytes, child) { Some(v) => v as usize, None => break };
                if child_size < 16 || child.checked_add(child_size).is_none_or(|v| v > atom_end) { break; }
                if bytes.get(child + 4..child + 8) == Some(&b"data"[..]) && out.len() < 8 {
                    let image_start = child + 16;
                    let image_end = child + child_size;
                    if image_start < image_end && (image_end - image_start) as u64 <= MAX_COVER_BYTES {
                        out.push(bytes[image_start..image_end].to_vec());
                    }
                }
                child += child_size;
            }
        } else if kind == b"moov" || kind == b"udta" || kind == b"meta" || kind == b"ilst" {
            let child_start = if kind == b"meta" { payload.saturating_add(4) } else { payload };
            if child_start <= atom_end { mp4_ilst_covers(bytes, child_start, atom_end, depth + 1, out); }
        }
        at = atom_end;
    }
}

/// Reads the moov metadata without loading mdat or decoding video frames.
/// FFmpeg commonly exposes this same covr artwork as an attached_pic stream.
fn embedded_mp4_covers(path: &Path) -> Option<Vec<Vec<u8>>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut offset = 0u64;
    while offset.checked_add(8)? <= file_len {
        file.seek(SeekFrom::Start(offset)).ok()?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8]).ok()?;
        let size32 = u32::from_be_bytes(header[..4].try_into().ok()?);
        let kind = &header[4..8];
        let (size, header_len) = if size32 == 1 {
            file.read_exact(&mut header[8..16]).ok()?;
            (u64::from_be_bytes(header[8..16].try_into().ok()?), 16u64)
        } else if size32 == 0 { (file_len - offset, 8u64) } else { (u64::from(size32), 8u64) };
        if size < header_len || offset.checked_add(size)? > file_len { return None; }
        if kind == b"moov" {
            if size > MAX_MP4_METADATA_BYTES { return None; }
            let payload_len = usize::try_from(size - header_len).ok()?;
            let mut payload = vec![0; payload_len];
            file.read_exact(&mut payload).ok()?;
            let mut covers = Vec::new();
            mp4_ilst_covers(&payload, 0, payload.len(), 0, &mut covers);
            return Some(covers);
        }
        offset = offset.checked_add(size)?;
    }
    Some(Vec::new())
}

/// Decodes a cover to straight-alpha BGRA, preserving its aspect ratio and bounding its longest side.
fn decode_cover(bytes: &[u8], size: u32) -> Option<Bgra> {
    // Reject pathological dimensions before allocating the decoded pixel buffer.
    let (source_width, source_height) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format().ok()?.into_dimensions().ok()?;
    if source_width == 0 || source_height == 0 || source_width > 16_384 || source_height > 16_384
        || u64::from(source_width) * u64::from(source_height) > 64 * 1024 * 1024
    {
        return None;
    }
    let image = image::load_from_memory(bytes).ok()?;
    let image = image.thumbnail(size.clamp(16, 1024), size.clamp(16, 1024)).to_rgba8();
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 || width > crate::video_thumb::MAX_SIDE || height > crate::video_thumb::MAX_SIDE {
        return None;
    }
    let mut data = image.into_raw();
    for pixel in data.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    Some(Bgra { width, height, data })
}

/// A sibling folder.jpg is the sidecar cover for MP4 and the fallback cover for MKV.
fn sibling_folder_cover(path: &Path, size: u32) -> Option<Bgra> {
    let cover = path.parent()?.join("folder.jpg");
    let meta = std::fs::metadata(&cover).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_COVER_BYTES { return None; }
    let bytes = std::fs::read(cover).ok()?;
    decode_cover(&bytes, size)
}

/// Cover selection is separate from frame decoding: invalid or unsupported images simply fall through.
fn video_cover(path: &Path, size: u32) -> Option<Bgra> {
    let ext = path.extension()?;
    let is_mkv = ext.eq_ignore_ascii_case("mkv");
    if !is_mkv && !ext.eq_ignore_ascii_case("mp4") {
        return None;
    }
    let embedded = if is_mkv {
        embedded_mkv_covers(path).map(|items| items.into_iter().map(|(_, bytes)| bytes).collect())
    } else {
        embedded_mp4_covers(path)
    };
    if let Some(covers) = embedded {
        for bytes in covers {
            if let Some(pic) = decode_cover(&bytes, size) { return Some(pic); }
        }
    }
    sibling_folder_cover(path, size)
}

/// Opens the file, decodes its first picture and makes the thumbnail on the GPU. A video that starts black (a fade, a film's or an
/// episode's titles) gives a picture from further in: left to Windows, a folder of episodes showed the streaming service's intro on
/// every one, or only the player's icon where Windows has no decoder for the codec.
fn make(converters: &mut HashMap<usize, Converter>, path: &Path, size: u32) -> Option<Bgra> {
    // Covers are cheap metadata/picture reads; use them before starting the video decoder.
    if let Some(cover) = video_cover(path, size) {
        return Some(cover);
    }
    // (counted from here: opening a long film and its first picture take from the same 5 s)
    let until = Instant::now() + FURTHER_LIMIT;
    // (only the start of a Matroska file is indexed: its whole table of a long film took over 5 s, issue 2116)
    let mut dec = rustdecoder::mkv::with_head_only(|| rustdecoder::VideoDecoder::open(path)).ok()?;
    let frame = dec.next_frame().ok()??;
    let pic = shrink(converters, &dec, &frame, size)?;
    if is_empty_green(&pic.data) {
        return None;
    }
    if !is_black(&pic.data) {
        return Some(pic);
    }
    // (a Matroska file's table is only its start here: it is opened again at each place, the others have their whole table)
    let mut whole = (!is_matroska(path)).then_some(dec);
    for place in FURTHER_IN {
        if Instant::now() >= until {
            break;
        }
        let pic = match &mut whole {
            Some(dec) => key_picture(converters, dec, size, |s| {
                let (first, last) = (s.iter().map(|s| s.pts).min()?, s.iter().map(|s| s.pts).max()?);
                Some(seek_point(s.iter().map(|s| (s.key, s.pts)), first + ((last - first) as f64 * place) as i64).0)
            }),
            None => rustdecoder::mkv::with_part_at(place, || VideoDecoder::open(path))
                .ok()
                .and_then(|mut dec| key_picture(converters, &mut dec, size, part_key)),
        };
        if let Some(pic) = pic.filter(|p| !is_black(&p.data) && !is_empty_green(&p.data)) {
            return Some(pic);
        }
    }
    None
}

/// The picture at the sync sample `pick` chooses.
fn key_picture(converters: &mut HashMap<usize, Converter>, dec: &mut VideoDecoder, size: u32, pick: impl FnOnce(&[rustdecoder::mp4::Sample]) -> Option<usize>) -> Option<Bgra> {
    let key = pick(&dec.track().samples)?;
    dec.seek_to_sample(key);
    let frame = dec.next_frame().ok()??;
    shrink(converters, dec, &frame, size)
}

/// The sync sample to show from the part of a Matroska file that was read: its first, or its last when the file has no index and the
/// part is the file's start, whose first picture is known to be black.
fn part_key(samples: &[rustdecoder::mp4::Sample]) -> Option<usize> {
    let first = samples.iter().position(|s| s.key)?;
    if samples[first].pts > 0 { Some(first) } else { samples.iter().rposition(|s| s.key) }
}

/// Whether the file is Matroska / WebM by its first bytes (its name can say something else).
fn is_matroska(path: &Path) -> bool {
    use std::io::Read;
    let mut head = Vec::new();
    std::fs::File::open(path).and_then(|f| f.take(1024).read_to_end(&mut head)).is_ok() && rustdecoder::mkv::is_ebml(&head)
}

/// A video opened for its pictures, and the last one shown.
struct Held {
    path: PathBuf,
    dec: VideoDecoder,
    at: Option<i64>,
}

/// The picture at `place` (0 to 1) of the video.
fn frame(converters: &mut HashMap<usize, Converter>, held: &mut Option<Held>, path: &Path, size: u32, place: f32) -> Option<Bgra> {
    if held.as_ref().is_none_or(|h| h.path != path) {
        *held = None;
        *held = Some(Held { path: path.to_path_buf(), dec: VideoDecoder::open(path).ok()?, at: None });
    }
    let h = held.as_mut()?;
    let samples = &h.dec.track().samples;
    let (first, last) = (samples.iter().map(|s| s.pts).min()?, samples.iter().map(|s| s.pts).max()?);
    let wanted = first + ((last - first) as f64 * f64::from(place)) as i64;
    let (key, key_pts) = seek_point(samples.iter().map(|s| (s.key, s.pts)), wanted);
    // (sliding on to the right decodes on from where it is, unless a later seek point is nearer)
    if h.at.is_none_or(|at| at > wanted || at < key_pts) {
        h.dec.seek_to_sample(key);
        h.at = None;
    }
    let until = Instant::now() + SEEK_LIMIT;
    let mut best = None;
    while best.is_none() || (h.at.is_some_and(|at| at < wanted) && Instant::now() < until) {
        let Some(f) = h.dec.next_frame().ok()? else { break };
        h.at = Some(f.pts);
        best = Some(f);
    }
    // (past the last picture: the next question starts from a seek point again)
    let Some(f) = best else {
        h.at = None;
        return None;
    };
    shrink(converters, &h.dec, &f, size)
}

/// The sample to start decoding at for the picture shown at `wanted`: the last one before it that needs no other, and its time.
fn seek_point(samples: impl Iterator<Item = (bool, i64)>, wanted: i64) -> (usize, i64) {
    samples.enumerate().filter(|(_, (key, pts))| *key && *pts <= wanted).map(|(i, (_, pts))| (i, pts)).max_by_key(|(_, pts)| *pts).unwrap_or((0, i64::MIN))
}

/// A decoded picture made small on the GPU.
fn shrink(converters: &mut HashMap<usize, Converter>, dec: &VideoDecoder, frame: &rustdecoder::Frame, size: u32) -> Option<Bgra> {
    let info = dec.info().clone();
    let params = Params { colour: Colorimetry::from_vui(&info.vui, info.width, info.height), rotation: info.rotation, flip: false };
    let gpu = dec.gpu();
    // (a device taken from rustdecoder's idle pool comes back as itself, so its converter is found again by the device's address)
    let key = windows::core::Interface::as_raw(&gpu.device) as usize;
    let mut conv = match converters.remove(&key) {
        Some(c) => c,
        None => {
            // (the first use of this device: from now on its work waits for the other programs' GPU work)
            low_gpu_priority(&gpu.device);
            Converter::new(&gpu.device, &gpu.context).ok()?
        }
    };
    let r = conv.thumbnail(&Source::from_frame(frame), &params, size);
    // (kept for the next picture on this device: only a converter that worked is)
    if r.is_ok() {
        converters.insert(key, conv);
    }
    let (w, h, mut data) = r.ok()?;
    if w == 0 || h == 0 || w > crate::video_thumb::MAX_SIDE || h > crate::video_thumb::MAX_SIDE || data.len() != (w * h * 4) as usize {
        return None;
    }
    // (the picture of a video is opaque)
    for p in data.chunks_exact_mut(4) {
        p[3] = 255;
    }
    Some(Bgra { width: w, height: h, data })
}

/// This process's CPU priority below normal (see `run`). Nothing happens when Windows refuses. `RUSTYFILES_VIDEO_PRIORITY` =
/// `normal` or `background` (Windows' background mode) instead, for measuring the choice.
fn lower_priority() {
    use windows::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, PROCESS_MODE_BACKGROUND_BEGIN, SetPriorityClass};
    let how = std::env::var("RUSTYFILES_VIDEO_PRIORITY").unwrap_or_default();
    unsafe {
        let _ = match how.trim() {
            "normal" => return,
            "background" => SetPriorityClass(GetCurrentProcess(), PROCESS_MODE_BACKGROUND_BEGIN),
            _ => SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS),
        };
    }
}

/// The lowest GPU scheduling priority (-7) for `device`'s work: the desktop's compositor and the game in front are served first.
fn low_gpu_priority(device: &windows::Win32::Graphics::Direct3D11::ID3D11Device) {
    use windows::Win32::Graphics::Dxgi::IDXGIDevice;
    use windows::core::Interface;
    // (`RUSTYFILES_VIDEO_GPU=normal`: left as it is, for measuring the choice)
    if std::env::var("RUSTYFILES_VIDEO_GPU").is_ok_and(|v| v.trim() == "normal") {
        return;
    }
    if let Ok(dxgi) = device.cast::<IDXGIDevice>() {
        let _ = unsafe { dxgi.SetGPUThreadPriority(-7) };
    }
}

/// Whether BGRA pixels are the green of an empty decoded picture (issue 4224): the decoder hands back a surface
/// with nothing in it and the colour conversion turns that into one flat green with almost no blue or red in it.
/// A real picture keeps some blue or red somewhere or varies across the frame. Every 7th pixel is looked at and
/// nearly all of them have to be that green, so a green scene is still a thumbnail and only the empty picture is
/// left to Windows like a black one.
fn is_empty_green(bgra: &[u8]) -> bool {
    let (mut green, mut n) = (0u64, 0u64);
    for p in bgra.chunks_exact(4).step_by(7) {
        let (b, g, r) = (p[0] as u32, p[1] as u32, p[2] as u32);
        if (40..=190).contains(&g) && r < 32 && b < 32 && g > r + 40 && g > b + 40 {
            green += 1;
        }
        n += 1;
    }
    n > 0 && green * 10 >= n * 9
}

/// Whether BGRA pixels are (nearly) black: the mean of the blue, green and red values below `BLACK`. Every 7th pixel is looked at.
fn is_black(bgra: &[u8]) -> bool {
    let (mut sum, mut n) = (0u64, 0u64);
    for p in bgra.chunks_exact(4).step_by(7) {
        sum += (p[0] as u64 + p[1] as u64 + p[2] as u64) / 3;
        n += 1;
    }
    n > 0 && (sum as f64 / n as f64) < BLACK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ebml_test_element(id: &[u8], payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() < 127);
        let mut out = id.to_vec();
        out.push(0x80 | payload.len() as u8);
        out.extend_from_slice(payload);
        out
    }

    fn ebml_test_attached(name: &str, mime: &str, data: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend(ebml_test_element(&[0x46, 0x6E], name.as_bytes()));
        payload.extend(ebml_test_element(&[0x46, 0x60], mime.as_bytes()));
        payload.extend(ebml_test_element(&[0x46, 0x5C], data));
        ebml_test_element(&[0x61, 0xA7], &payload)
    }

    /// Embedded cover.jpg wins over folder.jpg even when it appears later in the Attachments element.
    #[test]
    fn mkv_embedded_cover_selection_prefers_cover_jpg() {
        let mut attachments = Vec::new();
        attachments.extend(ebml_test_attached("folder.jpg", "image/jpeg", b"folder"));
        attachments.extend(ebml_test_attached("cover.jpg", "image/jpeg", b"cover"));
        let attachments = ebml_test_element(&[0x19, 0x41, 0xA4, 0x69], &attachments);
        let segment = ebml_test_element(&[0x18, 0x53, 0x80, 0x67], &attachments);
        let mut bytes = ebml_test_element(&[0x1A, 0x45, 0xDF, 0xA3], &[]);
        bytes.extend(segment);
        let path = std::env::temp_dir().join(format!("rf-mkv-cover-{}.mkv", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let covers = embedded_mkv_covers(&path).unwrap();
                assert_eq!(covers.first().map(|(name, _)| name.as_str()), Some("cover.jpg"));
                assert_eq!(covers.first().map(|(_, bytes)| bytes.as_slice()), Some(&b"cover"[..]));
        let _ = std::fs::remove_file(path);
    }

    /// PNG attachments and non-standard image names are accepted for decoder validation.
    #[test]
    fn mkv_accepts_png_and_nonstandard_image_attachment_names() {
        let mut attachments = Vec::new();
        attachments.extend(ebml_test_attached("cover.png", "image/png", b"png-bytes"));
        attachments.extend(ebml_test_attached("poster.jpg", "application/octet-stream", b"jpeg-bytes"));
        let attachments = ebml_test_element(&[0x19, 0x41, 0xA4, 0x69], &attachments);
        let segment = ebml_test_element(&[0x18, 0x53, 0x80, 0x67], &attachments);
        let mut bytes = ebml_test_element(&[0x1A, 0x45, 0xDF, 0xA3], &[]);
        bytes.extend(segment);
        let path = std::env::temp_dir().join(format!("rf-mkv-image-covers-{}.mkv", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let covers = embedded_mkv_covers(&path).unwrap();
        assert_eq!(covers.len(), 2);
        assert!(covers.iter().any(|(name, data)| name == "cover.png" && data == b"png-bytes"));
        assert!(covers.iter().any(|(name, data)| name == "poster.jpg" && data == b"jpeg-bytes"));
        let _ = std::fs::remove_file(path);
    }


    fn mp4_test_atom(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 8);
        out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn mp4_reads_covr_data_artwork() {
        let mut data_payload = Vec::new();
        data_payload.extend_from_slice(&13u32.to_be_bytes());
        data_payload.extend_from_slice(&0u32.to_be_bytes());
        data_payload.extend_from_slice(b"jpeg-cover");
        let data = mp4_test_atom(b"data", &data_payload);
        let covr = mp4_test_atom(b"covr", &data);
        let ilst = mp4_test_atom(b"ilst", &covr);
        let mut meta_payload = vec![0, 0, 0, 0];
        meta_payload.extend(ilst);
        let meta = mp4_test_atom(b"meta", &meta_payload);
        let udta = mp4_test_atom(b"udta", &meta);
        let moov = mp4_test_atom(b"moov", &udta);
        let path = std::env::temp_dir().join(format!("rf-mp4-cover-{}.mp4", std::process::id()));
        std::fs::write(&path, &moov).unwrap();
        let covers = embedded_mp4_covers(&path).unwrap();
        assert_eq!(covers, vec![b"jpeg-cover".to_vec()]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn mp4_without_moov_artwork_returns_empty() {
        let ftyp = mp4_test_atom(b"ftyp", b"isom0000");
        let path = std::env::temp_dir().join(format!("rf-mp4-no-cover-{}.mp4", std::process::id()));
        std::fs::write(&path, ftyp).unwrap();
        assert!(embedded_mp4_covers(&path).unwrap().is_empty());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn an_invalid_image_is_not_a_cover() {
        assert!(decode_cover(b"not an image", 256).is_none());
    }

    /// A black picture is not a thumbnail; a dark but not black one is.
    #[test]
    fn a_place_is_decoded_from_the_seek_point_before_it() {
        let samples = [(true, 0), (false, 10), (true, 20), (false, 30)];
        let at = |wanted| super::seek_point(samples.into_iter(), wanted).0;
        assert_eq!((at(0), at(19), at(20), at(99)), (0, 0, 2, 2));
        assert_eq!(super::seek_point(samples.into_iter(), -5), (0, i64::MIN), "a clip that starts late begins at its start");
    }

    #[test]
    fn a_black_first_picture_is_told_from_a_dark_one() {
        assert!(is_black(&vec![0u8; 4 * 64]));
        assert!(is_black(&[4u8, 6, 5, 255].repeat(64)));
        assert!(!is_black(&[30u8, 30, 30, 255].repeat(64)));
        assert!(!is_black(&[200u8, 200, 200, 255].repeat(64)));
        assert!(!is_black(&[]), "nothing to look at is not black");
    }

    /// The part of a film further in shows its first sync sample; the start of one without an index, its last.
    #[test]
    fn a_part_of_a_film_shows_a_sync_sample_that_is_not_the_first_picture() {
        let of = |v: &[(bool, i64)]| v.iter().map(|&(key, pts)| rustdecoder::mp4::Sample { offset: 0, size: 1, dts: pts, pts, key }).collect::<Vec<_>>();
        assert_eq!(part_key(&of(&[(false, 90), (true, 100), (false, 110), (true, 120)])), Some(1));
        assert_eq!(part_key(&of(&[(true, 0), (false, 10), (true, 20), (false, 30)])), Some(2));
        assert_eq!(part_key(&of(&[(false, 5)])), None);
    }

    /// An empty green picture is not a thumbnail; a green scene with blue and red in it is.
    #[test]
    fn an_empty_green_first_picture_is_told_from_a_green_scene() {
        assert!(is_empty_green(&[0u8, 77, 0, 255].repeat(64)));
        assert!(is_empty_green(&[2u8, 110, 3, 255].repeat(64)));
        assert!(!is_empty_green(&[40u8, 160, 60, 255].repeat(64)), "grass keeps its blue and red");
        assert!(!is_empty_green(&[200u8, 200, 200, 255].repeat(64)));
        assert!(!is_empty_green(&[0u8, 20, 0, 255].repeat(64)), "a dark green picture is a picture");
        assert!(!is_empty_green(&[]), "nothing to look at is not green");
    }

    /// The helper opens full paths of real video files, and asks the shell about folders and PDFs, only.
    #[test]
    fn the_helper_refuses_what_is_not_a_file_of_a_container_it_reads() {
        let dir = std::env::temp_dir().join(format!("rf-video-helper-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ok = dir.join("a.mp4");
        std::fs::write(&ok, b"x").unwrap();
        std::fs::create_dir_all(dir.join("folder.mp4")).unwrap();
        assert!(allowed(&ok));
        // (a folder is the shell's to draw, whatever its name; never opened as a video. Issue 5483)
        assert!(allowed(&dir.join("folder.mp4")) && crate::video_thumb::is_for_shell(&dir.join("folder.mp4")));
        assert!(!allowed(&dir.join("missing.pdf")) && !allowed(Path::new(r"\\.\pipe\x.pdf")) && !allowed(Path::new("a.pdf")));
        assert!(!allowed(&dir.join("missing.mp4")));
        assert!(!allowed(Path::new("a.mp4")), "not a full path");
        assert!(!allowed(Path::new(r"\\.\pipe\x.mp4")));
        assert!(!allowed(Path::new(r"C:\Windows\notepad.exe")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file that is no video gives nothing and never a panic.
    #[test]
    fn a_file_that_is_no_video_gives_none() {
        let dir = std::env::temp_dir().join(format!("rf-video-helper-b-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("broken.mp4");
        std::fs::write(&p, b"this is not a movie").unwrap();
        let mut c = HashMap::new();
        assert!(make(&mut c, &p, 256).is_none());
        assert!(make(&mut c, &dir.join("missing.mp4"), 256).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
