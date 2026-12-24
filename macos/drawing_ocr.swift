import Foundation
import Vision

// Offline OCR. Return normalised bottom-left coordinates, without guessing units.
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.recognitionLanguages = ["ru-RU", "en-US"]
request.minimumTextHeight = 0.002
do { try VNImageRequestHandler(url: url).perform([request]) } catch { exit(1) }
var rows = [[String:Any]]()
for result in request.results ?? [] {
    guard let candidate = result.topCandidates(1).first, candidate.confidence >= 0.5 else {continue}
    let box = result.boundingBox
    rows.append(["text":candidate.string, "box":[box.minX,box.minY,box.maxX,box.maxY]])
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
