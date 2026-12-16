import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO

let args = CommandLine.arguments
guard args.count == 5 else {
    fputs("Usage: mux_mp4 <frames_dir> <audio_wav> <output_mp4> <fps>\n", stderr)
    exit(1)
}

let framesDir = URL(fileURLWithPath: args[1])
let audioURL = URL(fileURLWithPath: args[2])
let outURL = URL(fileURLWithPath: args[3])
let fps = Int32(args[4]) ?? 30

let fm = FileManager.default
let frameFiles = try fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension.lowercased() == "jpg" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }

guard !frameFiles.isEmpty else {
    fputs("Error: No JPEG frames found in \(framesDir.path)\n", stderr)
    exit(1)
}
print("Encoding \(frameFiles.count) frames at \(fps)fps with VideoToolbox H.264...")

let tmpVideoURL = outURL.deletingPathExtension().appendingPathExtension("video_only.mp4")
try? fm.removeItem(at: tmpVideoURL)
try? fm.removeItem(at: outURL)

let width = 1920
let height = 1080

// Step 1: Encode JPEG frames to H.264 video-only MP4 via AVAssetWriter
let writer = try AVAssetWriter(outputURL: tmpVideoURL, fileType: .mp4)
let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 10_000_000,
        AVVideoMaxKeyFrameIntervalKey: Int(fps * 2),
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    ],
]
let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
videoInput.expectsMediaDataInRealTime = false

let pixelAttrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32ARGB),
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
    kCVPixelBufferCGImageCompatibilityKey as String: true,
    kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(
    assetWriterInput: videoInput,
    sourcePixelBufferAttributes: pixelAttrs
)
writer.add(videoInput)
guard writer.startWriting() else {
    fputs("Failed to start writer: \(String(describing: writer.error))\n", stderr)
    exit(1)
}
writer.startSession(atSourceTime: .zero)

let colorSpace = CGColorSpaceCreateDeviceRGB()
let bitmapInfo = CGImageAlphaInfo.noneSkipFirst.rawValue

for (idx, url) in frameFiles.enumerated() {
    while !videoInput.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.002)
    }
    autoreleasepool {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            fputs("Failed to load frame \(url.lastPathComponent)\n", stderr)
            exit(1)
        }
        var pbOpt: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pbOpt)
        guard status == kCVReturnSuccess, let pb = pbOpt else {
            fputs("Failed to allocate pixel buffer\n", stderr)
            exit(1)
        }
        CVPixelBufferLockBaseAddress(pb, [])
        if let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(pb),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) {
            ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        let pts = CMTime(value: CMTimeValue(idx), timescale: fps)
        if !adaptor.append(pb, withPresentationTime: pts) {
            fputs("Failed to append frame \(idx): \(String(describing: writer.error))\n", stderr)
            exit(1)
        }
    }
    if (idx + 1) % 450 == 0 || idx + 1 == frameFiles.count {
        print("  encoded \(idx + 1)/\(frameFiles.count) frames")
        fflush(stdout)
    }
}

videoInput.markAsFinished()
let writeSem = DispatchSemaphore(value: 0)
writer.finishWriting { writeSem.signal() }
writeSem.wait()
guard writer.status == .completed else {
    fputs("Video writer failed: \(String(describing: writer.error))\n", stderr)
    exit(1)
}
print("Video track complete. Muxing AAC audio track...")

// Step 2: Mux H.264 video + WAV audio (encoded to AAC) into final fast-start MP4
let comp = AVMutableComposition()
let videoAsset = AVURLAsset(url: tmpVideoURL)
let audioAsset = AVURLAsset(url: audioURL)

let videoTracks = videoAsset.tracks(withMediaType: .video)
let audioTracks = audioAsset.tracks(withMediaType: .audio)
guard let vTrack = videoTracks.first, let aTrack = audioTracks.first else {
    fputs("Missing tracks for muxing\n", stderr)
    exit(1)
}

let compVideo = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
let compAudio = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!

let minDur = CMTimeMinimum(videoAsset.duration, audioAsset.duration)
try compVideo.insertTimeRange(CMTimeRange(start: .zero, duration: minDur), of: vTrack, at: .zero)
try compAudio.insertTimeRange(CMTimeRange(start: .zero, duration: minDur), of: aTrack, at: .zero)

guard let exporter = AVAssetExportSession(asset: comp, presetName: AVAssetExportPreset1920x1080) else {
    fputs("Failed to create AVAssetExportSession\n", stderr)
    exit(1)
}
exporter.outputURL = outURL
exporter.outputFileType = .mp4
exporter.shouldOptimizeForNetworkUse = true

let expSem = DispatchSemaphore(value: 0)
exporter.exportAsynchronously { expSem.signal() }
expSem.wait()

guard exporter.status == .completed else {
    fputs("Export failed: \(String(describing: exporter.error))\n", stderr)
    exit(1)
}
try? fm.removeItem(at: tmpVideoURL)
let attrs = try fm.attributesOfItem(atPath: outURL.path)
let szMB = Double((attrs[.size] as? UInt64) ?? 0) / (1024.0 * 1024.0)
print(String(format: "SUCCESS! Final MP4: %@ (%.2f MB, %.2fs)", outURL.path, szMB, CMTimeGetSeconds(minDur)))
