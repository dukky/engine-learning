// How many operations of a kind a core of Apple's GPU does: SIMD groups of 32 a nanosecond and core, for the bit work of a chess board.
//   clang++ -std=c++17 -O2 -ObjC++ -fobjc-arc -framework Metal -framework Foundation metal/optest.mm -o bin/optest; bin/optest CORES
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    @autoreleasepool {
        const int cores = argc > 1 ? atoi(argv[1]) : 10;
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [d newCommandQueue];
        struct Op { const char *name, *type, *text; };
        const std::vector<Op> ops = {
            {"add 32", "uint", "a += b"}, {"xor 32", "uint", "a ^= b"}, {"and-add 32", "uint", "a = (a & b) + c"}, {"shift by constant", "uint", "a = (a << 5) ^ b"},
            {"shift only, variable", "uint", "a = a << (b & 7)"}, {"mul 32", "uint", "a *= b"}, {"mul high 32", "uint", "a = mulhi(a, b)"}, {"mul 16", "ushort", "a *= b"}, {"add 16", "ushort", "a += b"}, {"shift 16", "ushort", "a = (ushort)(a << 3) ^ b"},
            {"popcount", "uint", "a = popcount(a) ^ b"}, {"ctz", "uint", "a = ctz(a) ^ b"}, {"clz", "uint", "a = clz(a) ^ b"}, {"reverse bits", "uint", "a = reverse_bits(a) ^ b"}, {"extract bits", "uint", "a = extract_bits(a, 3, 20) ^ b"},
            {"select", "uint", "a = a > b ? c : a + 1"}, {"min", "uint", "a = min(a, b) ^ c"}, {"fma", "float", "a = fma(a, b, c)"}, {"float mul", "float", "a = a * b"},
            {"add 64", "ulong", "a += b"}, {"sub 64", "ulong", "a = b - a"}, {"xor 64", "ulong", "a ^= b"}, {"shift 64 by 7", "ulong", "a = (a << 7) ^ b"}, {"shift 64 by variable", "ulong", "a = (a << (b & 63)) ^ c"}, {"mul 64", "ulong", "a *= b"},
            {"ctz 64", "ulong", "a = ctz(a) ^ b"}, {"a & a - 1, 64", "ulong", "a = (a & (a - 1)) ^ b"}, {"rotate 32", "uint", "a = rotate(a, 7u)"}, {"to float and back", "uint", "a = (uint)(float)a"},
        };
        for (const Op& op : ops) {
            std::string body;
            for (int i = 0; i < 16; i++) body += std::string(op.text) + "; ";
            const std::string src = "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp math_mode(safe)\nkernel void k(device " + std::string(op.type) + "* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n" + op.type +
                " s[4] = {o[0], o[1], o[2], o[3]}, b = o[4], c = o[5];\n s[0] += i; s[1] += i; for (int n = 0; n < 400; n++) {\n" +
                "{ " + op.type + " a = s[0]; " + body + " s[0] = a; } { " + op.type + " a = s[1]; " + body + " s[1] = a; } }\n if (s[0] + s[1] == 12345) o[9] = 1; }\n";
            NSError* e = nil;
            id<MTLLibrary> l = [d newLibraryWithSource:@(src.c_str()) options:nil error:&e];
            if (!l) { printf("%s: %s\n", op.name, e.localizedDescription.UTF8String); continue; }
            id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e];
            id<MTLBuffer> b = [d newBufferWithLength:256 options:0];
            for (int i = 0; i < 64; i++) ((uint32_t*)b.contents)[i] = 0x9E3779B9u * (i + 1);
            if (std::string(op.type) == "float") for (int i = 0; i < 64; i++) ((float*)b.contents)[i] = 0.9f;
            std::vector<double> t;
            const int groups = 20000;
            for (int i = 0; i < 6; i++) {
                id<MTLCommandBuffer> c = [q commandBuffer];
                id<MTLComputeCommandEncoder> n = [c computeCommandEncoder];
                [n setComputePipelineState:p]; [n setBuffer:b offset:0 atIndex:0];
                [n dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [n endEncoding]; [c commit]; [c waitUntilCompleted];
                t.push_back(c.GPUEndTime - c.GPUStartTime);
            }
            std::sort(t.begin(), t.end());
            printf("%-24s %6.2f\n", op.name, (double)groups * 400 * 32 / t[0] / 1e9 / cores);
        }
    }
}
