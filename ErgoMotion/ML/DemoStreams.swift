//
//  DemoStreams.swift — short REAL recordings from UCI-HAR test subjects.
//
//  The trainer exports one continuous recording each of SITTING, STANDING and
//  WALKING, taken from test subjects the models never saw. The app replays them
//  at 50 Hz in demo mode (the iOS Simulator has no motion sensors), so even the
//  demo runs on genuine UCI-HAR data.
//

import Foundation

public struct UCIDemoStreams: Codable, Sendable {
    public struct Stream: Codable, Sendable {
        /// Original UCI-HAR activity name, e.g. "SITTING".
        public var uciActivity: String
        /// UCI-HAR test subject number.
        public var subject: Int
        /// 50 Hz samples: [totalAcc x y z, bodyAcc x y z, gyro x y z] in UCI-HAR units (g, rad/s).
        public var samples: [[Double]]

        public init(uciActivity: String, subject: Int, samples: [MotionSample]) {
            self.uciActivity = uciActivity
            self.subject = subject
            self.samples = samples.map {
                [$0.totalAcc.x, $0.totalAcc.y, $0.totalAcc.z,
                 $0.bodyAcc.x, $0.bodyAcc.y, $0.bodyAcc.z,
                 $0.gyro.x, $0.gyro.y, $0.gyro.z]
            }
        }

        /// The i-th sample, looping at the end of the recording.
        public func sample(at i: Int) -> MotionSample {
            let s = samples[i % samples.count]
            return MotionSample(totalAcc: SIMD3(s[0], s[1], s[2]),
                                bodyAcc: SIMD3(s[3], s[4], s[5]),
                                gyro: SIMD3(s[6], s[7], s[8]))
        }

        public var seconds: Double { Double(samples.count) / FeatureExtractor.sampleRate }
    }

    /// Keyed by ErgoMotion class: "sitting", "standing", "active".
    public var streams: [String: Stream]

    public init(streams: [String: Stream]) { self.streams = streams }

    public static func load(from url: URL) throws -> UCIDemoStreams {
        try JSONCoding.decoder.decode(UCIDemoStreams.self, from: Data(contentsOf: url))
    }

    public func write(to url: URL) throws {
        try JSONCoding.encoder(pretty: false).encode(self).write(to: url)
    }
}
