// Batched evaluation of a policy net and a value net (.mcn shapes, threat inputs) on the
// Apple GPU, behind a C interface that src/gpu.rs of gumbel-search loads with dlopen
// (geval.cu has the same interface for CUDA). Half-precision weights; the matrix products
// are MPSMatrixMultiplication, the rest our own kernels. System frameworks only.
import Foundation
import Metal
import MetalPerformanceShaders

let kernels = """
#include <metal_stdlib>
using namespace metal;
constant uint H1 [[function_constant(0)]];
constant uint H2 [[function_constant(1)]];
kernel void sparse(device const ushort* idx [[buffer(0)]], device const half4* w [[buffer(1)]], device const half4* b [[buffer(2)]],
                   device half4* out [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    float4 s = float4(b[g.x]);
    for (uint k = 0; k < 36; k++) { uint i = idx[g.y * 36 + k]; if (i == 0xffff) break; s += float4(w[i * (H1 / 4) + g.x]); }
    out[g.y * (H1 / 4) + g.x] = half4(max(s, 0.0f));
}
kernel void policy(device const ushort* mv [[buffer(0)]], device const ushort* pos [[buffer(1)]], device const half4* w [[buffer(2)]],
                   device const half4* b2 [[buffer(3)]], device const float* bp [[buffer(4)]], device const half4* h [[buffer(5)]],
                   device float* out [[buffer(6)]], uint t [[thread_position_in_grid]]) {
    uint m = mv[t];
    device const half4* a = w + m * (H2 / 4);
    device const half4* x = h + uint(pos[t]) * (H2 / 4);
    float s = bp[m];
    for (uint i = 0; i < H2 / 4; i++) s += dot(float4(a[i]), float4(max(x[i] + b2[i], 0.0h)));
    out[t] = s;
}
kernel void value(device const half* h [[buffer(0)]], device const half* b2 [[buffer(1)]], device const float* w1 [[buffer(2)]],
                  device const float* b1 [[buffer(3)]], device const float* w3 [[buffer(4)]], device const float* b3 [[buffer(5)]],
                  device float* out [[buffer(6)]], uint p [[thread_position_in_grid]]) {
    float v[32];
    for (uint j = 0; j < 32; j++) v[j] = b1[j];
    for (uint i = 0; i < H2; i++) { float x = max(h[p * H2 + i] + b2[i], 0.0h); for (uint j = 0; j < 32; j++) v[j] += x * w1[i * 32 + j]; }
    float3 o = float3(b3[0], b3[1], b3[2]);
    for (uint j = 0; j < 32; j++) o += max(v[j], 0.0f) * float3(w3[j * 3], w3[j * 3 + 1], w3[j * 3 + 2]);
    o -= max(o.x, max(o.y, o.z)); o = exp(o); o /= o.x + o.y + o.z;
    out[p * 3] = o.x; out[p * 3 + 1] = o.y; out[p * 3 + 2] = o.z;
}
"""
let maxMoves = 64 // per position on average

final class Trunk {
    let h1: Int, h2: Int, w1: MTLBuffer, b1: MTLBuffer, w2: MTLBuffer, b2: MTLBuffer, sparse: MTLComputePipelineState
    var mul: [Int: MPSMatrixMultiplication] = [:]
    init(_ g: Geval, _ nIn: Int, _ h1: Int, _ h2: Int, _ p: UnsafePointer<UnsafePointer<Float>?>) {
        self.h1 = h1; self.h2 = h2
        w1 = g.half(p[0]!, nIn * h1); b1 = g.half(p[1]!, h1); w2 = g.half(p[2]!, h1 * h2); b2 = g.half(p[3]!, h2)
        sparse = g.pipe("sparse", h1, h2)
    }
}

final class Slot {
    let idx: MTLBuffer, mv: MTLBuffer, pos: MTLBuffer, logits: MTLBuffer, wdl: MTLBuffer, x: [MTLBuffer], y: [MTLBuffer]
    var cb: MTLCommandBuffer?
    init(_ g: Geval) {
        let n = g.maxB
        idx = g.buf(n * 72); mv = g.buf(n * maxMoves * 2); pos = g.buf(n * maxMoves * 2); logits = g.buf(n * maxMoves * 4); wdl = g.buf(n * 12)
        x = g.trunks.map { g.buf(n * $0.h1 * 2) }; y = g.trunks.map { g.buf(n * $0.h2 * 2) }
    }
}

final class Geval {
    let dev = MTLCreateSystemDefaultDevice()!, queue: MTLCommandQueue, lib: MTLLibrary, maxB: Int
    var trunks: [Trunk] = [], slots: [Slot] = [], heads: [MTLBuffer] = []
    var pPolicy: MTLComputePipelineState!, pValue: MTLComputePipelineState!
    init(_ d: UnsafePointer<UInt32>, _ p: UnsafePointer<UnsafePointer<Float>?>) {
        queue = dev.makeCommandQueue()!; lib = try! dev.makeLibrary(source: kernels, options: nil)
        let v = (0..<7).map { Int(d[$0]) } // inputs, policy H1 H2, value H1 H2, largest batch, slots
        maxB = v[5]
        trunks = [Trunk(self, v[0], v[1], v[2], p)]
        heads = [half(p[4]!, 4162 * v[2]), full(p[5]!, 4162)]
        pPolicy = pipe("policy", v[1], v[2])
        if v[3] > 0 { // a value net too (the engine keeps its values on the CPU and sends none)
            trunks.append(Trunk(self, v[0], v[3], v[4], p + 6))
            heads += [full(p[10]!, v[4] * 32), full(p[11]!, 32), full(p[12]!, 96), full(p[13]!, 3)]
            pValue = pipe("value", v[3], v[4])
        }
        slots = (0..<v[6]).map { _ in Slot(self) }
    }
    func buf(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: n, options: .storageModeShared)! }
    func half(_ p: UnsafePointer<Float>, _ n: Int) -> MTLBuffer {
        let b = buf(n * 2), q = b.contents().bindMemory(to: Float16.self, capacity: n)
        for i in 0..<n { q[i] = Float16(p[i]) }
        return b
    }
    func full(_ p: UnsafePointer<Float>, _ n: Int) -> MTLBuffer { dev.makeBuffer(bytes: p, length: n * 4, options: .storageModeShared)! }
    func pipe(_ name: String, _ h1: Int, _ h2: Int) -> MTLComputePipelineState {
        let c = MTLFunctionConstantValues(); var a = UInt32(h1), b = UInt32(h2)
        c.setConstantValue(&a, type: .uint, index: 0); c.setConstantValue(&b, type: .uint, index: 1)
        return try! dev.makeComputePipelineState(function: try! lib.makeFunction(name: name, constantValues: c))
    }
    func run(_ cb: MTLCommandBuffer, _ p: MTLComputePipelineState, _ b: [MTLBuffer], _ size: MTLSize, _ group: MTLSize) {
        let e = cb.makeComputeCommandEncoder()!; e.setComputePipelineState(p)
        for (i, x) in b.enumerated() { e.setBuffer(x, offset: 0, index: i) }
        e.dispatchThreads(size, threadsPerThreadgroup: group); e.endEncoding()
    }
    func submit(_ s: Slot, _ n: Int, _ moves: Int) {
        let cb = queue.makeCommandBufferWithUnretainedReferences()!, r = min(maxB, (n + 15) & ~15)
        for (k, t) in trunks.enumerated() {
            run(cb, t.sparse, [s.idx, t.w1, t.b1, s.x[k]], MTLSize(width: t.h1 / 4, height: n, depth: 1), MTLSize(width: min(t.h1 / 4, 256), height: 1, depth: 1))
            let m = t.mul[r] ?? MPSMatrixMultiplication(device: dev, transposeLeft: false, transposeRight: false, resultRows: r, resultColumns: t.h2, interiorColumns: t.h1, alpha: 1, beta: 0)
            t.mul[r] = m
            func mat(_ b: MTLBuffer, _ rows: Int, _ c: Int) -> MPSMatrix { MPSMatrix(buffer: b, descriptor: MPSMatrixDescriptor(rows: rows, columns: c, rowBytes: c * 2, dataType: .float16)) }
            m.encode(commandBuffer: cb, leftMatrix: mat(s.x[k], r, t.h1), rightMatrix: mat(t.w2, t.h1, t.h2), resultMatrix: mat(s.y[k], r, t.h2))
        }
        if moves > 0 { run(cb, pPolicy, [s.mv, s.pos, heads[0], trunks[0].b2, heads[1], s.y[0], s.logits], MTLSize(width: moves, height: 1, depth: 1), MTLSize(width: 64, height: 1, depth: 1)) }
        if trunks.count > 1 { run(cb, pValue, [s.y[1], trunks[1].b2, heads[2], heads[3], heads[4], heads[5], s.wdl], MTLSize(width: n, height: 1, depth: 1), MTLSize(width: 16, height: 1, depth: 1)) }
        cb.commit(); s.cb = cb
    }
}

private func G(_ h: UnsafeMutableRawPointer) -> Geval { Unmanaged<Geval>.fromOpaque(h).takeUnretainedValue() }
@_cdecl("geval_open") public func gevalOpen(_ d: UnsafePointer<UInt32>, _ p: UnsafePointer<UnsafePointer<Float>?>) -> UnsafeMutableRawPointer? {
    MTLCreateSystemDefaultDevice() == nil ? nil : Unmanaged.passRetained(Geval(d, p)).toOpaque()
}
/// 0 inputs u16 [n][36], 1 move rows u16, 2 position of each move u16, 3 logits f32, 4 win/draw/loss f32 [n][3]
@_cdecl("geval_buffer") public func gevalBuffer(_ h: UnsafeMutableRawPointer, _ slot: UInt32, _ which: UInt32) -> UnsafeMutableRawPointer {
    let s = G(h).slots[Int(slot)]; return [s.idx, s.mv, s.pos, s.logits, s.wdl][Int(which)].contents()
}
@_cdecl("geval_submit") public func gevalSubmit(_ h: UnsafeMutableRawPointer, _ slot: UInt32, _ n: UInt32, _ moves: UInt32) {
    autoreleasepool { let g = G(h); g.submit(g.slots[Int(slot)], Int(n), Int(moves)) }
}
/// Waits for the slot's batch; the GPU's own time in ns, or a negative number on an error.
@_cdecl("geval_wait") public func gevalWait(_ h: UnsafeMutableRawPointer, _ slot: UInt32) -> Int64 {
    let s = G(h).slots[Int(slot)]; guard let c = s.cb else { return -1 }
    c.waitUntilCompleted(); s.cb = nil
    return c.status == .completed ? Int64((c.gpuEndTime - c.gpuStartTime) * 1e9) : -2
}
