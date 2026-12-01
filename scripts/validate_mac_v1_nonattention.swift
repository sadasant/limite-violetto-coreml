// Replays one compiled component with pinned upstream tensor inputs.
import CoreML
import Foundation

struct Tensor: Decodable {
    let name: String
    let shape: [Int]
    let dtype: String
}

struct Case: Decodable {
    let inputs: [Tensor]
    let outputs: [Tensor]
}

guard CommandLine.arguments.count >= 3 else {
    fatalError("usage: validate model.mlmodelc case-directory...")
}
let configuration = MLModelConfiguration()
configuration.computeUnits = .cpuOnly
let model = try MLModel(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]), configuration: configuration)
for path in CommandLine.arguments.dropFirst(2) {
    let dir = URL(fileURLWithPath: path, isDirectory: true)
    let fixture = try JSONDecoder().decode(Case.self, from: Data(contentsOf: dir.appendingPathComponent("case.json")))
    precondition(Set(fixture.inputs.map(\.name)) == Set(model.modelDescription.inputDescriptionsByName.keys))
    var inputs: [String: MLFeatureValue] = [:]
    for tensor in fixture.inputs {
        let data = try Data(contentsOf: dir.appendingPathComponent("input-\(tensor.name).bin"))
        precondition(data.count == tensor.shape.reduce(1, *) * 4)
        switch tensor.dtype {
        case "int32":
            // MLShapedArray<Int32> bridged as a feature supplied token 0
            // for a nonzero singleton on macOS 26.3.1. Use a multiarray explicitly.
            let array = try MLMultiArray(shape: tensor.shape.map(NSNumber.init), dataType: .int32)
            array.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in
                precondition(data.copyBytes(to: buffer) == data.count)
            }
            inputs[tensor.name] = MLFeatureValue(multiArray: array)
        case "float32":
            inputs[tensor.name] = MLFeatureValue(shapedArray: MLShapedArray<Float32>(data: data, shape: tensor.shape))
        default:
            fatalError("Unexpected fixture type: \(tensor.dtype)")
        }
    }
    let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    precondition(result.featureNames == Set(fixture.outputs.map(\.name)))
    for tensor in fixture.outputs {
        let value = result.featureValue(for: tensor.name)!.multiArrayValue!
        precondition(value.dataType == .float32 && value.shape.map(\.intValue) == tensor.shape,
                     "Unexpected output type or shape for \(tensor.name)")
        try MLShapedArray<Float32>(value).scalars.withUnsafeBytes {
            try Data($0).write(to: dir.appendingPathComponent("actual-\(tensor.name).bin"))
        }
    }
}
