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
        for name in ["720p30", "720p60"] {
            let asset = AVURLAsset(url: root.appendingPathComponent("public/media/aethervsr-testclip-\(name)-h264.mp4"))
            let tracks = try await asset.loadTracks(withMediaType: .video)
            let track = try XCTUnwrap(tracks.first)
            let fps = Double(try await track.load(.nominalFrameRate))
            let assetDuration = try await asset.load(.duration).seconds
            let duration = try await VideoSource.playableDuration(asset: asset, track: track, fps: fps)
            func shown(at seconds: Double) throws -> Double {
                let time = CMTime(seconds: seconds, preferredTimescale: 60000)
                return try XCTUnwrap(track.makeSampleCursor(presentationTimeStamp: time)).presentationTimeStamp.seconds
            }
            let target = duration - 0.1
            XCTAssertGreaterThan(duration, try shown(at: assetDuration), name)
            XCTAssertLessThanOrEqual(abs(try shown(at: target) - target), 2 / fps, name)
            let unbounded = assetDuration - 0.1
            XCTAssertGreaterThan(unbounded - (try shown(at: unbounded)), 2 / fps, "\(name) no longer shows why the duration is bounded")
        }
    }
}
