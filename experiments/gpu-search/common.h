// Host-side helpers shared by the experiment programs (CPU + Metal).
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <chrono>
#include <thread>
#include "chess.h"

static inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline std::string read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::string s; char buf[65536]; size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
    fclose(f); return s;
}
// Directory holding the sources (kernels are compiled from them at run time).
static inline std::string src_dir() {
    std::string f = __FILE__; return f.substr(0, f.rfind('/'));
}
// The kernels are compiled at run time, from the copy build.sh took when it built the binary, so that
// editing a source cannot pair a new kernel with an old host.
static inline std::string kernel_dir() { return src_dir() + "/bin/kernels"; }
// Reads a source file, expanding local #include "x" lines (the run-time compiler has no include path).
static inline std::string read_expanded(const std::string& name) {
    std::string src = read_file(kernel_dir() + "/" + name), out; size_t pos = 0;
    while (pos < src.size()) {
        size_t e = src.find('\n', pos); if (e == std::string::npos) e = src.size();
        std::string line = src.substr(pos, e - pos);
        if (line.rfind("#include \"", 0) == 0) { size_t q = line.find('"', 10); out += read_expanded(line.substr(10, q - 10)); }
        else out += line + "\n";
        pos = e + 1;
    }
    return out;
}
static inline id<MTLLibrary> build_library(id<MTLDevice> dev, const std::vector<std::string>& files,
                                           const std::string& defines = "") {
    std::string src = defines;
    for (auto& f : files) src += read_expanded(f) + "\n";
    NSError* err = nil;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
    if (!lib) { fprintf(stderr, "MSL compile error: %s\n", err.localizedDescription.UTF8String); exit(1); }
    return lib;
}
static inline id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) { fprintf(stderr, "pipeline %s: %s\n", name, err.localizedDescription.UTF8String); exit(1); }
    return ps;
}
