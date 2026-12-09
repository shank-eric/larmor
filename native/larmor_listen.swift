// larmor_listen.swift — Larmor's listen-only capture helper: a meeting app's audio and the microphone,
// both from ONE ScreenCaptureKit stream (one clock, so the channels line up), as framed 16 kHz mono PCM.
//
// Stdout, little-endian, repeated:  u8 channel | u32 pts_ms | u32 nbytes | nbytes of int16 mono pcm
//   channel 0 = the microphone ("eric"), 1 = the app's audio ("others"); pts_ms = ms since the first
//   buffer of either channel (SCK may send no app buffers while the app is silent, so Python cannot
//   recover time from sample counts).
// Stderr: "FORMAT sr=<rate> ch=2" first, then log lines.
// Exit codes: 0 clean stop (SIGTERM/SIGINT, or the user ending the share from the macOS screen-sharing
//   indicator: SCStreamError userStopped, which must not be restarted), 1 any other stream error (the caller restarts it),
//   2 Screen & System Audio Recording permission missing, 3 the app isn't running,
//   4 Microphone permission missing.
//
// Args: --app <bundle id> (repeatable, default com.microsoft.teams2; helper processes whose id starts
//   with "<id>." are included), --rate <hz> (default 16000), --synthetic, --help.
//   --synthetic writes a fixed two-channel sample in the same framing and exits 0. It runs before ANY
//   ScreenCaptureKit, AVFoundation capture, permission or mic call, so it raises no privacy prompt:
//   tests/phone feeds it through larmor_listen.py's HelperSource.
//
// The mic is plain capture, NOT VoiceProcessingIO (a VPIO unit ducks other apps' mic, i.e. Teams would
// stop hearing Eric). Use headphones: there is no echo canceller.
//
// Build:  swiftc -O larmor_listen.swift -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist \
//           -Xlinker larmor_listen_Info.plist -o larmor_listen
//   (run in native/; the linker ad hoc signs it, like larmor_audio. The embedded Info.plist carries the
//   microphone usage text a bare command-line tool needs to be asked for the mic.)
// Run:    ./larmor_listen   (needs Screen & System Audio Recording and Microphone permission)

import Foundation

setvbuf(stdout, nil, _IOFBF, 1 << 16)

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// MARK: framing

let outLock = NSLock()

func writeFrame(channel: UInt8, ptsMs: UInt32, pcm: Data) {
    var head = Data(capacity: 9)
    head.append(channel)
    var p = ptsMs.littleEndian
    var n = UInt32(pcm.count).littleEndian
    withUnsafeBytes(of: &p) { head.append(contentsOf: $0) }
    withUnsafeBytes(of: &n) { head.append(contentsOf: $0) }
    outLock.lock()
    defer { outLock.unlock() }
    for part in [head, pcm] {
        var off = 0
        part.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            while off < part.count {
                let w = fwrite(raw.baseAddress! + off, 1, part.count - off, stdout)
                if w <= 0 { exit(1) }      // the reader is gone
                off += w
            }
        }
    }
    fflush(stdout)
}

// MARK: --synthetic (mirrors tests/phone/fake_listen_helper.py: same bursts, same chunking)

func runSynthetic() -> Never {
    let sr = 16000, frame = 512, total = 320
    // (channel, first frame, last frame, tone Hz); every edge is on a 512-sample frame boundary.
    let bursts: [(Int, Int, Int, Double)] = [
        (0, 5, 44, 300), (0, 75, 94, 500), (1, 40, 79, 700), (1, 90, 109, 700), (0, 150, 152, 1500),
        (1, 200, 219, 900), (1, 260, 279, 1100), (0, 300, 319, 1300),
    ]
    let amp = 0.3
    var chans = [[Int16]](repeating: [Int16](repeating: 0, count: total * frame), count: 2)
    for (ch, first, last, hz) in bursts {
        for n in 0..<((last - first + 1) * frame) {
            chans[ch][first * frame + n] = Int16(truncatingIfNeeded: Int(amp * 32767 * sin(2 * Double.pi * hz * Double(n) / Double(sr))))
        }
    }
    let raw: [Data] = chans.map { c in
        var d = Data(capacity: c.count * 2)
        for s in c { var v = s.littleEndian; withUnsafeBytes(of: &v) { d.append(contentsOf: $0) } }
        return d
    }
    err("FORMAT sr=\(sr) ch=2")
    let chunks = [1000, 1730, 702, 2048, 466]      // bytes per frame, even but never aligned to a VAD frame
    let end = total * frame * 2
    var pos = [0, 0]
    var i = 0
    while pos[0] < end || pos[1] < end {
        for ch in 0...1 {
            let n = chunks[(i + ch) % chunks.count]
            let stop = min(pos[ch] + n, end)
            if stop > pos[ch] {
                let pts = UInt32(pos[ch] / 2 * 1000 / sr)
                writeFrame(channel: UInt8(ch), ptsMs: pts, pcm: raw[ch].subdata(in: pos[ch]..<stop))
                pos[ch] = stop
            }
        }
        i += 1
    }
    exit(0)
}

// MARK: args (all before any capture framework is touched)

var apps: [String] = []
var rate = 16000
var synthetic = false
var argv = Array(CommandLine.arguments.dropFirst())
while !argv.isEmpty {
    let a = argv.removeFirst()
    switch a {
    case "--app": if let v = argv.first { apps.append(v); argv.removeFirst() }
    case "--rate": if let v = argv.first, let r = Int(v), r > 0 { rate = r; argv.removeFirst() }
    case "--synthetic": synthetic = true
    case "--help", "-h":
        print("usage: larmor_listen [--app BUNDLE_ID]... [--rate HZ] [--synthetic]\n"
            + "Framed 16 kHz mono PCM of a meeting app (channel 1) and the mic (channel 0) on stdout.\n"
            + "--synthetic writes a fixed two-channel sample and exits (no capture, no permissions).")
        exit(0)
    default: err("unknown argument \(a)"); exit(1)
    }
}
if synthetic { runSynthetic() }
if apps.isEmpty { apps = ["com.microsoft.teams2"] }

// Everything below is the real capture. Only here are the capture frameworks used.
// MARK: capture

import AVFoundation
import CoreGraphics
import CoreMedia
import ScreenCaptureKit

func isScreenDenied(_ e: Error) -> Bool { (e as NSError).code == -3801 }

/// Exit only when no frame is being written: taking `outLock` waits out a writer mid-frame (a cut frame would
/// desync the reader), and the lock is never released, so no later writer can start one. A writer blocked on
/// a full pipe would hold the lock forever, so the wait is bounded and then `_exit` (no flush: a half frame
/// in the stdio buffer is dropped by the reader).
func finish(_ code: Int32) -> Never {
    if outLock.lock(before: Date(timeIntervalSinceNow: 2)) { exit(code) }
    _exit(code)
}

/// SCStreamError.userStopped: the user ended the share from the macOS screen-sharing indicator.
func isUserStopped(_ e: Error) -> Bool { (e as NSError).code == -3817 }

/// Converts one channel's CMSampleBuffers to int16 mono at `rate`. One converter per channel (it is stateful).
final class ChannelConverter {
    let channel: UInt8
    var converter: AVAudioConverter?
    var inFormat: AVAudioFormat?
    let outFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: Double(rate), channels: 1, interleaved: true)!

    init(channel: UInt8) { self.channel = channel }

    var warned = Set<String>()
    /// Say once per channel and reason that audio is being dropped (a silent empty channel is the worst outcome).
    func warnOnce(_ why: String) {
        if warned.insert(why).inserted { err("channel \(channel): dropping audio: \(why)") }
    }

    /// An input format AVAudioConverter can use. AVAudioFormat(streamDescription:) returns nil for more than 2
    /// channels without a layout, so a wider input (an audio interface or aggregate device as the mic) gets an
    /// explicit discrete layout; the converter then takes its first channel for the mono output.
    func makeFormat(_ asbd: AudioStreamBasicDescription) -> AVAudioFormat? {
        var d = asbd
        if let f = AVAudioFormat(streamDescription: &d) { return f }
        guard d.mChannelsPerFrame > 2,
              let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | d.mChannelsPerFrame)
        else { return nil }
        return AVAudioFormat(streamDescription: &d, channelLayout: layout)
    }

    func pcm(_ sb: CMSampleBuffer) -> Data? {
        guard let desc = CMSampleBufferGetFormatDescription(sb),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(desc) else {
            warnOnce("no audio format description"); return nil
        }
        guard let fmt = makeFormat(asbd.pointee) else {
            warnOnce("no usable AVAudioFormat for \(asbd.pointee.mChannelsPerFrame) ch at \(asbd.pointee.mSampleRate) Hz")
            return nil
        }
        let frames = AVAudioFrameCount(CMSampleBufferGetNumSamples(sb))
        guard frames > 0 else { return nil }                      // an empty buffer carries nothing
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: frames) else {
            warnOnce("could not allocate an input buffer"); return nil
        }
        inBuf.frameLength = frames
        let st = CMSampleBufferCopyPCMDataIntoAudioBufferList(sb, at: 0, frameCount: Int32(frames), into: inBuf.mutableAudioBufferList)
        if st != noErr { err("copy pcm failed \(st)"); return nil }
        if inFormat == nil || inFormat! != fmt {
            inFormat = fmt
            converter = AVAudioConverter(from: fmt, to: outFormat)
            if converter != nil && fmt.channelCount > 2 {
                converter!.channelMap = [0]                       // mono out of a wide input: take channel 0
            }
            err("channel \(channel) input \(fmt.sampleRate) Hz \(fmt.channelCount) ch")
        }
        guard let conv = converter else {
            warnOnce("no converter from \(fmt.channelCount) ch at \(fmt.sampleRate) Hz to mono at \(rate) Hz")
            return nil
        }
        let cap = AVAudioFrameCount(Double(frames) * Double(rate) / fmt.sampleRate) + 64
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: cap) else {
            warnOnce("could not allocate an output buffer"); return nil
        }
        var fed = false
        var cerr: NSError?
        conv.convert(to: outBuf, error: &cerr) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true
            status.pointee = .haveData
            return inBuf
        }
        if let e = cerr { err("convert failed \(e)"); return nil }
        let n = Int(outBuf.frameLength)
        guard n > 0, let p = outBuf.int16ChannelData?[0] else { return nil }
        return Data(bytes: p, count: n * 2)
    }
}

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    let mic = ChannelConverter(channel: 0)
    let app = ChannelConverter(channel: 1)
    var origin: Double?
    let originLock = NSLock()

    func ptsMs(_ sb: CMSampleBuffer) -> UInt32 {
        let t = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb))
        originLock.lock()
        if origin == nil { origin = t }
        let o = origin!
        originLock.unlock()
        return UInt32(max(0, min((t - o) * 1000, Double(UInt32.max))))
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sb: CMSampleBuffer, of type: SCStreamOutputType) {
        guard sb.isValid else { return }                 // a buffer SCK marks invalid has no usable samples
        let conv: ChannelConverter
        switch type {
        case .microphone: conv = mic
        case .audio: conv = app
        default: return                              // the 2x2 video frames are discarded
        }
        guard let pcm = conv.pcm(sb), !pcm.isEmpty else { return }
        writeFrame(channel: conv.channel, ptsMs: ptsMs(sb), pcm: pcm)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        err("stream stopped: \(error)")
        // The user's own stop is final (exit 0, no restart); anything else is a stream error to restart.
        finish(isUserStopped(error) ? 0 : isScreenDenied(error) ? 2 : 1)
    }
}

// Is the app up? Checked first, so a missing app doesn't raise any permission prompt.
func appIsRunning(_ id: String) -> Bool {
    NSWorkspace.shared.runningApplications.contains { a in
        guard let b = a.bundleIdentifier else { return false }
        return b == id || b.hasPrefix(id + ".")
    }
}
if !apps.contains(where: appIsRunning) {
    err("the app isn't running: \(apps.joined(separator: ", "))")
    finish(3)
}

// Screen & System Audio Recording: raise the prompt once, then give up with 2 (the user reruns after allowing).
if !CGPreflightScreenCaptureAccess() {
    _ = CGRequestScreenCaptureAccess()
    err("Screen & System Audio Recording permission is missing")
    finish(2)
}

// Microphone.
switch AVCaptureDevice.authorizationStatus(for: .audio) {
case .authorized: break
case .notDetermined:
    let sem = DispatchSemaphore(value: 0)
    var ok = false
    AVCaptureDevice.requestAccess(for: .audio) { ok = $0; sem.signal() }
    sem.wait()
    if !ok { err("Microphone permission was refused"); finish(4) }
default:
    err("Microphone permission is missing")
    finish(4)
}

err("FORMAT sr=\(rate) ch=2")

let capture = Capture()
let queue = DispatchQueue(label: "larmor.listen.audio")
var stream: SCStream?

signal(SIGTERM, SIG_IGN)
signal(SIGINT, SIG_IGN)
var sources: [DispatchSourceSignal] = []
for sig in [SIGTERM, SIGINT] {
    let s = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    s.setEventHandler {
        guard let st = stream else { finish(0) }
        st.stopCapture { _ in finish(0) }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { finish(0) }
    }
    s.resume()
    sources.append(s)
}

SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: false) { content, error in
    if let e = error {
        err("shareable content: \(e)")
        finish(isScreenDenied(e) ? 2 : 1)
    }
    guard let content = content, let display = content.displays.first else { err("no display"); finish(1) }
    let matched = content.applications.filter { a in
        apps.contains { a.bundleIdentifier == $0 || a.bundleIdentifier.hasPrefix($0 + ".") }
    }
    if matched.isEmpty { err("the app has no capturable process yet"); finish(3) }
    err("capturing: " + matched.map { $0.bundleIdentifier }.joined(separator: ", "))

    let filter = SCContentFilter(display: display, including: matched, exceptingWindows: [])
    let cfg = SCStreamConfiguration()
    cfg.width = 2                                   // SCK needs a display even for audio only: keep video minimal
    cfg.height = 2
    cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)
    cfg.queueDepth = 3
    cfg.capturesAudio = true
    cfg.excludesCurrentProcessAudio = true
    cfg.sampleRate = rate
    cfg.channelCount = 1
    cfg.captureMicrophone = true

    let st = SCStream(filter: filter, configuration: cfg, delegate: capture)
    stream = st
    do {
        try st.addStreamOutput(capture, type: .screen, sampleHandlerQueue: queue)
        try st.addStreamOutput(capture, type: .audio, sampleHandlerQueue: queue)
        try st.addStreamOutput(capture, type: .microphone, sampleHandlerQueue: queue)
    } catch {
        err("add output: \(error)")
        finish(1)
    }
    st.startCapture { e in
        if let e = e {
            err("start: \(e)")
            finish(isScreenDenied(e) ? 2 : 1)
        }
        err("capture started")
    }
}

dispatchMain()
