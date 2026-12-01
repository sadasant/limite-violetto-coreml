// Native CPU prediction for the fixed-shape attention experiment. Files are
// little-endian Float32, contiguous in [batch, head, position, channel] order.
import CoreML
import Foundation

guard CommandLine.arguments.count == 3 else { fatalError("usage: replay model.mlmodelc io-directory") }
let dir = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
let config = MLModelConfiguration()
config.computeUnits = .cpuOnly
let model = try MLModel(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]), configuration: config)
var inputs = [String: MLFeatureValue]()
for (name, description) in model.modelDescription.inputDescriptionsByName {
    let constraint = description.multiArrayConstraint!
    let shape = constraint.shape.map(\.intValue)
    let data = try Data(contentsOf: dir.appendingPathComponent(name + ".f32"))
    guard constraint.dataType == .float32, data.count == shape.reduce(1, *) * 4 else {
        fatalError("Unexpected input type or byte count for \(name)")
    }
    inputs[name] = MLFeatureValue(shapedArray: MLShapedArray<Float32>(data: data, shape: shape))
}
let prediction = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
let output = prediction.featureValue(for: "attention")!.multiArrayValue!
guard output.dataType == .float32, output.shape == inputs["q"]!.multiArrayValue!.shape else { fatalError("Unexpected output") }
for name in prediction.featureNames {
    let tensor = prediction.featureValue(for: name)!.multiArrayValue!
    guard tensor.dataType == .float32 else { fatalError("Unexpected output type: \(name)") }
    try MLShapedArray<Float32>(tensor).scalars.withUnsafeBytes {
        try Data($0).write(to: dir.appendingPathComponent(name + ".f32"), options: .withoutOverwriting)
    }
}
