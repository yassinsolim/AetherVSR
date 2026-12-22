import AVFoundation
@testable import PlaybackCore
import XCTest

final class VideoSourceTests: XCTestCase {
    func testDurationStopsAtFinalFrame() {
        let value = VideoSource.playableDuration(asset: 6.177, trackEnd: 6.177, lastSample: 5.9452, fps: 29.138315)
        XCTAssertLessThanOrEqual(abs(value - 0.1 - 5.9452), 2 / 29.138315)
        XCTAssertEqual(VideoSource.playableDuration(asset: 3, trackEnd: 2, lastSample: nil, fps: 30), 2)
        XCTAssertEqual(VideoSource.playableDuration(asset: 2, trackEnd: .nan, lastSample: nil, fps: 30), 2)
    }

    /// The controller clamps seeks to `duration - 0.1` and rejects a frame more than two frames from the target.
    @MainActor func testCommittedClipsSeekToAFrameWithinTolerance() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        for (name, lastFrame) in [("720p30", 5.9452), ("720p60", 3.97997)] {
            let asset = AVURLAsset(url: root.appendingPathComponent("public/media/aethervsr-testclip-\(name)-h264.mp4"))
            let tracks = try await asset.loadTracks(withMediaType: .video)
            let track = try XCTUnwrap(tracks.first)
            let fps = Double(try await track.load(.nominalFrameRate))
            let assetDuration = try await asset.load(.duration), range = try await track.load(.timeRange)
            let duration = try await VideoSource.playableDuration(asset: asset, track: track, fps: fps)
            func shown(at seconds: Double) throws -> Double {
                let time = CMTime(seconds: seconds, preferredTimescale: 60000)
                return try XCTUnwrap(track.makeSampleCursor(presentationTimeStamp: time)).presentationTimeStamp.seconds
            }
            let target = duration - 0.1, frame = try shown(at: target)
            print("\(name): fps \(fps), asset \(assetDuration.seconds), track end \(range.end.seconds), last sample \(try shown(at: assetDuration.seconds)), "
                + "duration \(duration), target \(target), frame \(frame), unclamped \(assetDuration.seconds - 0.1) -> \(try shown(at: assetDuration.seconds - 0.1))")
            XCTAssertGreaterThan(duration, lastFrame, name)
            XCTAssertLessThanOrEqual(abs(frame - target), 2 / fps, name)
        }
    }
}
