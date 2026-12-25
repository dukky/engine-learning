// What Apple's GPU can fetch the way the search does: SIMD groups that read (or write) pieces of 1,536 or 3,072 bytes at random places
// of an area of a given size, 16 bytes a thread. metal/memtest.mm: clang++ -std=c++17 -O2 -ObjC++ -fobjc-arc -framework Metal -framework Foundation
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <vector>
static const char* SRC = R"(
#include <metal_stdlib>
using namespace metal;
struct A { uint area, times, rows, mode; };  // area: pieces of 512 bytes
kernel void k(device uint4* m [[buffer(0)]], constant A& a [[buffer(1)]], device uint* out [[buffer(2)]],
              uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint x = g * 2654435761u + 12345u;
    uint4 s = 0;
    for (uint i = 0; i < a.times; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const uint at = a.mode == 2 ? (g * a.times + i) * a.rows % (a.area - a.rows + 1) : x % (a.area / a.rows) * a.rows;
        for (uint r = 0; r < a.rows; r++) {
            if (a.mode == 1) m[(at + r) * 32 + lane] = s + x;
            else s += m[(at + r) * 32 + lane];
        }
    }
    s.x += s.y + s.z + s.w;
    if (s.x == 77) out[0] = 1;
}
)";
int main() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [d newCommandQueue];
        NSError* e = nil;
        id<MTLLibrary> l = [d newLibraryWithSource:@(SRC) options:nil error:&e];
        if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e];
        id<MTLBuffer> m = [d newBufferWithLength:3ull << 30 options:MTLResourceStorageModePrivate], out = [d newBufferWithLength:16 options:0];
        struct { uint32_t area, times, rows, mode; } a;
        printf("GB/s of 8 runs' median. area MB: random reads of 1.5 KB, of 3 KB, of 512 bytes, in a row (3 KB), random writes of 3 KB\n");
        for (double mb : {0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 75.0, 300.0, 1000.0, 3000.0}) {
            printf("%7.1f:", mb);
            for (int k = 0; k < 5; k++) {
                a = {(uint32_t)(mb * 2048), 64, k == 0 ? 3u : k == 2 ? 1u : 6u, k == 3 ? 2u : k == 4 ? 1u : 0u};
                const int groups = 16384;
                std::vector<double> t;
                for (int i = 0; i < 8; i++) {
                    id<MTLCommandBuffer> c = [q commandBuffer];
                    id<MTLComputeCommandEncoder> n = [c computeCommandEncoder];
                    [n setComputePipelineState:p]; [n setBuffer:m offset:0 atIndex:0]; [n setBytes:&a length:sizeof a atIndex:1]; [n setBuffer:out offset:0 atIndex:2];
                    [n dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [n endEncoding]; [c commit]; [c waitUntilCompleted];
                    t.push_back(c.GPUEndTime - c.GPUStartTime);
                }
                std::sort(t.begin(), t.end());
                printf(" %7.1f", (double)groups * a.times * a.rows * 512 / t[t.size() / 2] / 1e9);
            }
            printf("\n");
        }
    }
}
