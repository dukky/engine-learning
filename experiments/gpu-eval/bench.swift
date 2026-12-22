// Positions per second and latency against batch size on the Apple GPU, for
// nets of several shapes (random weights, half precision).
//   mlp H1 H2:    today's shape: 36 active of 4612 inputs -> H1 -> H2 -> 40 move logits + value
//   conv C B:     embedding 64 squares -> C planes, B residual blocks of two 3x3 convolutions
//   att D L:      64 square tokens of width D, L layers (8 heads, feed-forward 2D)
// conv and att end in a from-to policy (64 x 64, 40 entries gathered) and a value head.
// mlp uses our kernels plus MPSMatrixMultiplication, the others MPSGraph.
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }
func buf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 16), options: .storageModeShared)! }
func randomHalf(_ n: Int, _ s: Float) -> MTLBuffer {
    let b = buf(n * 2), p = b.contents().bindMemory(to: Float16.self, capacity: n)
    for i in 0..<n { p[i] = Float16(Float.random(in: -s...s)) }
    return b
}

let src = """
#include <metal_stdlib>
using namespace metal;
constant uint H1 [[function_constant(0)]];
constant uint H2 [[function_constant(1)]];
kernel void sparse(device const ushort* idx [[buffer(0)]], device const half* w [[buffer(1)]], device half* out [[buffer(2)]],
                   uint2 g [[thread_position_in_grid]]) {
    // g.x: group of 4 outputs, g.y: position
    half4 s = 0;
    device const half4* w4 = (device const half4*)w;
    for (uint k = 0; k < 36; k++) { uint i = idx[g.y * 36 + k]; if (i == 0xffff) break; s += w4[i * (H1 / 4) + g.x]; }
    ((device half4*)out)[g.y * (H1 / 4) + g.x] = max(s, half4(0));
}
kernel void head(device const ushort* mv [[buffer(0)]], device const half* w [[buffer(1)]], device const half* h [[buffer(2)]],
                 device float* out [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint m = mv[g.y * 40 + g.x];
    device const half4* a = (device const half4*)w + m * (H2 / 4);
    device const half4* b = (device const half4*)h + g.y * (H2 / 4);
    float s = 0;
    for (uint i = 0; i < H2 / 4; i++) s += dot(float4(a[i]), float4(max(b[i], half4(0))));
    out[g.y * 40 + g.x] = s;
}
"""
let lib = try! dev.makeLibrary(source: src, options: nil)
func pipe(_ name: String, _ h1: Int, _ h2: Int) -> MTLComputePipelineState {
    let c = MTLFunctionConstantValues(); var a = UInt32(h1), b = UInt32(h2)
    c.setConstantValue(&a, type: .uint, index: 0); c.setConstantValue(&b, type: .uint, index: 1)
    return try! dev.makeComputePipelineState(function: try! lib.makeFunction(name: name, constantValues: c))
}

/// Submits one batch; the result waits for it and gives the GPU's own seconds.
typealias Encode = () -> () -> Double
func finish(_ c: MTLCommandBuffer) -> Double {
    c.waitUntilCompleted()
    if c.status == .error { print("GPU error \(String(describing: c.error))"); exit(1) }
    return c.gpuEndTime - c.gpuStartTime
}

/// Returns the encoder of one batch and its multiply-adds per position.
func mlp(_ h1: Int, _ h2: Int, _ B: Int) -> (Encode, Double) {
    let w1 = randomHalf(4612 * h1, 0.1), w2 = randomHalf(h1 * h2, 0.05), wp = randomHalf(4162 * h2, 0.1)
    let idx = buf(B * 72), mv = buf(B * 80), x = buf(B * h1 * 2), y = buf(B * h2 * 2), out = buf(B * 160)
    let pi = idx.contents().bindMemory(to: UInt16.self, capacity: B * 36), pm = mv.contents().bindMemory(to: UInt16.self, capacity: B * 40)
    for i in 0..<B * 36 { pi[i] = i % 36 < 28 ? UInt16.random(in: 0..<4612) : 0xffff }
    for i in 0..<B * 40 { pm[i] = UInt16.random(in: 0..<4162) }
    let ps = pipe("sparse", h1, h2), ph = pipe("head", h1, h2)
    let mm = MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: B, resultColumns: h2, interiorColumns: h1, alpha: 1, beta: 0)
    func mat(_ b: MTLBuffer, _ r: Int, _ c: Int) -> MPSMatrix { MPSMatrix(buffer: b, descriptor: MPSMatrixDescriptor(rows: r, columns: c, rowBytes: c * 2, dataType: .float16)) }
    let mx = mat(x, B, h1), mw = mat(w2, h1, h2), my = mat(y, B, h2)
    let e: Encode = {
        let cb = queue.makeCommandBuffer()!
        var c = cb.makeComputeCommandEncoder()!
        c.setComputePipelineState(ps); c.setBuffer(idx, offset: 0, index: 0); c.setBuffer(w1, offset: 0, index: 1); c.setBuffer(x, offset: 0, index: 2)
        c.dispatchThreads(MTLSize(width: h1 / 4, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: min(h1 / 4, 256), height: 1, depth: 1)); c.endEncoding()
        mm.encode(commandBuffer: cb, leftMatrix: mx, rightMatrix: mw, resultMatrix: my)
        c = cb.makeComputeCommandEncoder()!
        c.setComputePipelineState(ph); c.setBuffer(mv, offset: 0, index: 0); c.setBuffer(wp, offset: 0, index: 1); c.setBuffer(y, offset: 0, index: 2); c.setBuffer(out, offset: 0, index: 3)
        c.dispatchThreads(MTLSize(width: 40, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 40, height: 4, depth: 1)); c.endEncoding()
        cb.commit(); return { finish(cb) }
    }
    return (e, Double(28 * h1 + h1 * h2 + 40 * h2))
}

func graphNet(_ kind: String, _ C: Int, _ L: Int, _ B: Int) -> (Encode, Double) {
    let g = MPSGraph()
    let f16 = MPSDataType.float16
    func n(_ v: [Int]) -> [NSNumber] { v.map { NSNumber(value: $0) } }
    var macs = 0.0
    func weight(_ shape: [Int]) -> MPSGraphTensor {
        let k = shape.reduce(1, *)
        var d = [Float16](repeating: 0, count: k); let s = Float(1.0 / Double(shape.last!).squareRoot())
        for i in 0..<k { d[i] = Float16(Float.random(in: -s...s)) }
        return g.constant(d.withUnsafeBytes { Data($0) }, shape: n(shape), dataType: f16)
    }
    let inp = g.placeholder(shape: n([B, 64]), dataType: .int32, name: nil)
    let mvs = g.placeholder(shape: n([B, 40]), dataType: .int32, name: nil)
    func dense(_ x: MPSGraphTensor, _ a: Int, _ b: Int, _ per: Int) -> MPSGraphTensor {
        macs += Double(a * b * per)
        return g.addition(g.matrixMultiplication(primary: x, secondary: weight([a, b]), name: nil), weight([b]), name: nil)
    }
    var x = g.gather(withUpdatesTensor: weight([80, C]), indicesTensor: inp, axis: 0, batchDimensions: 0, name: nil) // [B,64,C]
    x = g.addition(x, weight([64, C]), name: nil)
    if kind == "conv" {
        x = g.reshape(x, shape: n([B, 8, 8, C]), name: nil)
        let d = MPSGraphConvolution2DOpDescriptor(strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1, paddingStyle: .TF_SAME, dataLayout: .NHWC, weightsLayout: .HWIO)!
        func conv(_ x: MPSGraphTensor) -> MPSGraphTensor {
            macs += Double(9 * C * C * 64)
            return g.addition(g.convolution2D(x, weights: weight([3, 3, C, C]), descriptor: d, name: nil), weight([C]), name: nil)
        }
        for _ in 0..<L { x = g.reLU(with: g.addition(x, conv(g.reLU(with: conv(x), name: nil)), name: nil), name: nil) }
        x = g.reshape(x, shape: n([B, 64, C]), name: nil)
    } else {
        let heads = 8, hd = C / 8
        func split(_ t: MPSGraphTensor) -> MPSGraphTensor { g.transposeTensor(g.reshape(t, shape: n([B, 64, heads, hd]), name: nil), dimension: 1, withDimension: 2, name: nil) }
        func norm(_ t: MPSGraphTensor) -> MPSGraphTensor { // RMS norm
            let r = g.mean(of: g.square(with: t, name: nil), axes: [2], name: nil)
            return g.multiplication(g.division(t, g.squareRoot(with: g.addition(r, g.constant(1e-3, dataType: f16), name: nil), name: nil), name: nil), weight([C]), name: nil)
        }
        for _ in 0..<L {
            let y = norm(x)
            let q = split(dense(y, C, C, 64)), k = split(dense(y, C, C, 64)), v = split(dense(y, C, C, 64))
            var s = g.matrixMultiplication(primary: q, secondary: g.transposeTensor(k, dimension: 2, withDimension: 3, name: nil), name: nil)
            s = g.addition(g.multiplication(s, g.constant(1 / Double(hd).squareRoot(), dataType: f16), name: nil), weight([heads, 64, 64]), name: nil) // learned position bias
            var o = g.matrixMultiplication(primary: g.softMax(with: s, axis: 3, name: nil), secondary: v, name: nil)
            macs += Double(2 * 64 * 64 * C)
            o = g.reshape(g.transposeTensor(o, dimension: 1, withDimension: 2, name: nil), shape: n([B, 64, C]), name: nil)
            x = g.addition(x, dense(o, C, C, 64), name: nil)
            x = g.addition(x, dense(g.reLU(with: dense(norm(x), C, 2 * C, 64), name: nil), 2 * C, C, 64), name: nil)
        }
    }
    let pd = 64
    let f = dense(x, C, pd, 64), t = dense(x, C, pd, 64)
    macs += Double(64 * 64 * pd)
    let pol = g.reshape(g.matrixMultiplication(primary: f, secondary: g.transposeTensor(t, dimension: 1, withDimension: 2, name: nil), name: nil), shape: n([B, 4096]), name: nil)
    let logits = g.gatherAlongAxis(1, updates: pol, indices: mvs, name: nil)
    let val = dense(g.reLU(with: dense(g.reshape(dense(x, C, 8, 64), shape: n([B, 512]), name: nil), 512, 64, 1), name: nil), 64, 3, 1)
    let bi = buf(B * 256), bm = buf(B * 160), bl = buf(B * 80), bv = buf(B * 6)
    let pi = bi.contents().bindMemory(to: Int32.self, capacity: B * 64), pm = bm.contents().bindMemory(to: Int32.self, capacity: B * 40)
    for i in 0..<B * 64 { pi[i] = Int32.random(in: 0..<77) }
    for i in 0..<B * 40 { pm[i] = Int32.random(in: 0..<4096) }
    func td(_ b: MTLBuffer, _ s: [Int], _ t: MPSDataType) -> MPSGraphTensorData { MPSGraphTensorData(b, shape: n(s), dataType: t) }
    let exe = g.compile(with: MPSGraphDevice(mtlDevice: dev), feeds: [inp: MPSGraphShapedType(shape: n([B, 64]), dataType: .int32), mvs: MPSGraphShapedType(shape: n([B, 40]), dataType: .int32)],
                        targetTensors: [logits, val], targetOperations: nil, compilationDescriptor: nil)
    let order = exe.feedTensors!.map { $0 === inp ? td(bi, [B, 64], .int32) : td(bm, [B, 40], .int32) }
    let outs = [td(bl, [B, 40], f16), td(bv, [B, 3], f16)]
    return ({
        let m = MPSCommandBuffer(from: queue)
        _ = exe.encode(to: m, inputs: order, results: outs, executionDescriptor: nil)
        let root = m.rootCommandBuffer; m.commit(); return { finish(root) }
    }, macs)
}

/// One batch at a time: submit, wait. Then `depth` batches in flight.
func measure(_ name: String, _ B: Int, _ e: @escaping Encode, _ macs: Double, _ secs: Double) {
    for _ in 0..<5 { autoreleasepool { _ = e()() } }
    var lat: [Double] = []; var gpu = 0.0
    let t0 = now()
    while now() - t0 < secs { autoreleasepool {
        let t = now(); gpu += e()(); lat.append(now() - t)
    } }
    let one = Double(lat.count * B) / (now() - t0); lat.sort(); let gpuUs = gpu / Double(lat.count) * 1e6
    var q: [() -> Double] = []; var n = 0; let t1 = now(); var enc = 0.0
    while now() - t1 < secs { autoreleasepool {
        let a = now(); q.append(e()); enc += now() - a
        if q.count == 3 { _ = q.removeFirst()(); n += 1 }
    } }
    let three = Double(n * B) / (now() - t1); q.forEach { _ = $0() }
    let f = { (x: Double) in String(format: "%.0f", x) }
    print("| \(name) | \(String(format: "%.2f", macs / 1e6)) | \(B) | \(f(lat[lat.count / 2] * 1e6)) | \(f(gpuUs)) | \(f(one)) | \(f(three)) | \(f(enc / Double(n + 2) * 1e6)) |")
    fflush(stdout)
}

let nets: [(String, Int, Int)] = {
    let a = CommandLine.arguments
    return a.count > 3 ? stride(from: 3, to: a.count - 2, by: 3).map { (a[$0], Int(a[$0 + 1])!, Int(a[$0 + 2])!) } : [("mlp", 1024, 256)]
}()
let secs = Double(CommandLine.arguments[1])!
let batches = CommandLine.arguments[2].split(separator: ",").map { Int($0)! }
print("| net | M mult-adds/pos | batch | latency us | GPU us | pos/s, 1 in flight | pos/s, 3 in flight | CPU encode us/batch |\n|---|---|---|---|---|---|---|---|")
for (k, a, b) in nets { for B in batches { autoreleasepool {
    let (e, m) = k == "mlp" ? mlp(a, b, B) : graphNet(k, a, b, B)
    measure("\(k) \(a)/\(b)", B, e, m, secs)
} } }
