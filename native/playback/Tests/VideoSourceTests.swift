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
    @MainActor func testCommittedClipsSeekWithinReachOfTheirLastFrame() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        for (name, lastFrame) in [("720p30", 5.9452), ("720p60", 3.97997)] {
            let asset = AVURLAsset(url: root.appendingPathComponent("public/media/aethervsr-testclip-\(name)-h264.mp4"))
            let tracks = try await asset.loadTracks(withMediaType: .video)
            let track = try XCTUnwrap(tracks.first)
            let fps = Double(try await track.load(.nominalFrameRate))
            let duration = try await VideoSource.playableDuration(asset: asset, track: track, fps: fps)
            XCTAssertGreaterThan(duration, lastFrame, name)
            XCTAssertLessThanOrEqual(abs(duration - 0.1 - lastFrame), 2 / fps, name)
        }
    }
}
