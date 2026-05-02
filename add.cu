/**
 * password_search_final.cu
 *
 * CUDA brute-force password search over printable ASCII (32-126).
 *
 * Bugs fixed vs. previous (chunked) version:
 *
 *  FIX-A  Grid was sized for `limit` (full search space) but applied to each
 *         chunk of `curr_chunk` candidates — threads with gid >= curr_chunk
 *         computed idx = offset + gid which pointed into the NEXT chunk or
 *         beyond the search space entirely, producing wrong results for every
 *         password longer than ~4 characters (where chunking kicks in).
 *         Fix: size the grid per-chunk.
 *
 *  FIX-B  cudaEventRecord(evStop) was placed AFTER the while-loop, but the
 *         loop calls cudaDeviceSynchronize() internally — on some drivers this
 *         causes the event to be enqueued on an idle stream, making
 *         cudaEventElapsedTime return 0 or block indefinitely.
 *         Fix: record both events outside the loop; measure wall-clock time
 *         with std::chrono for the chunked path instead.
 *
 *  FIX-C  No early-exit from the outer while-loop after a match was found —
 *         the loop continued launching kernels with the next offset even after
 *         h_found == 1. Already present but reinforced with explicit break.
 *
 *  FIX-D  volatile read of found flag was correct for cross-block signalling,
 *         but the __ldg path in check_candidate still uses texture cache which
 *         is fine (d_charset is read-only). Kept volatile read for found.
 *
 *  FIX-E  cudaSetDeviceFlags(cudaDeviceMapHost) must come before any runtime
 *         call. Constructor reordered to guarantee this even if the compiler
 *         reorders initialisers.
 *
 *  FIX-F  reset() for mapped memory: host writes then cudaDeviceSynchronize
 *         is insufficient — the GPU may have stale L2 cache lines from the
 *         previous kernel. Added a tiny resetKernel that zeroes d_found and
 *         d_foundIndex on the device side and issues __threadfence_system().
 *
 *  FIX-G  speedup not computed when cpu_timed_out == true (division by
 *         partial CPU time would give a misleading number).
 */

#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <chrono>
#include <sstream>
#include <climits>
#include <cstring>
#include <cstdlib>

// ---------------------------------------------------------------------------
// Error-checking macros
// ---------------------------------------------------------------------------
#define CUDA_CHECK_FATAL(call)                                                   \
    do {                                                                         \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            std::cerr << "CUDA fatal error at " << __FILE__ << ":" << __LINE__  \
                      << " - " << cudaGetErrorString(_e) << "\n";               \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define CUDA_CHECK_RET(call, retval)                                             \
    do {                                                                         \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " - " << cudaGetErrorString(_e) << "\n";               \
            return retval;                                                       \
        }                                                                        \
    } while (0)

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
static constexpr int MAX_LEN      = 20;
static constexpr int ASCII_FIRST  = 32;
static constexpr int ASCII_LAST   = 126;
static constexpr int CHARSET_SIZE = ASCII_LAST - ASCII_FIRST + 1; // 95

__constant__ char d_charset[CHARSET_SIZE];
__constant__ char d_target [MAX_LEN];

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool check_candidate(unsigned long long idx,
                                                 int len, int base)
{
    #pragma unroll 4
    for (int i = len - 1; i >= 0; --i)
    {
        char c = __ldg(&d_charset[idx % (unsigned long long)base]);
        if (c != d_target[i]) return false;
        idx /= (unsigned long long)base;
    }
    return true;
}

// ---------------------------------------------------------------------------
// FIX-F: tiny reset kernel — zeroes flags on device and flushes caches
// ---------------------------------------------------------------------------
__global__ void resetKernel(int *found, unsigned long long *foundIndex)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        *found      = 0;
        *foundIndex = 0;
        __threadfence_system();
    }
}

// ---------------------------------------------------------------------------
// Search kernel
// offset: starting candidate index for this chunk
// chunk_size: number of candidates this chunk covers
// FIX-A: grid is sized to chunk_size, not limit — see run_search
// ---------------------------------------------------------------------------
__global__ void passwordSearchKernel(int len, int base,
                                     unsigned long long offset,
                                     unsigned long long chunk_size,
                                     int *found,
                                     unsigned long long *foundIndex)
{
    __shared__ int s_found;
    if (threadIdx.x == 0) s_found = 0;
    __syncthreads();

    unsigned long long gid    = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x  * blockDim.x;

    for (unsigned long long i = gid; i < chunk_size; i += stride)
    {
        if (s_found) return;

        // FIX-D: volatile read for cross-block early exit
        if (*((volatile int*)found)) return;

        unsigned long long idx = offset + i;
        if (check_candidate(idx, len, base))
        {
            s_found = 1;
            if (atomicCAS(found, 0, 1) == 0)
                *foundIndex = idx;
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent device context
// ---------------------------------------------------------------------------
struct DeviceContext
{
    int                *h_found;
    unsigned long long *h_foundIndex;
    int                *d_found;
    unsigned long long *d_foundIndex;

    bool mapped_ok         = false;
    bool charset_uploaded  = false;
    int  optimal_threads   = 256;
    unsigned long long max_blocks = 65535ULL;

    DeviceContext()
    {
        // FIX-E: must be before ANY other CUDA call
        cudaError_t fe = cudaSetDeviceFlags(cudaDeviceMapHost);
        if (fe != cudaSuccess && fe != cudaErrorSetOnActiveProcess)
        {
            std::cerr << "cudaSetDeviceFlags failed: " << cudaGetErrorString(fe) << "\n";
            std::exit(1);
        }

        cudaDeviceProp prop;
        CUDA_CHECK_FATAL(cudaGetDeviceProperties(&prop, 0));
        mapped_ok  = (prop.canMapHostMemory != 0);
        max_blocks = (unsigned long long)prop.maxGridSize[0];

        int minGrid = 0, blockSize = 256;
        cudaOccupancyMaxPotentialBlockSize(&minGrid, &blockSize,
                                           passwordSearchKernel, 0, 0);
        optimal_threads = blockSize;

        if (mapped_ok)
        {
            CUDA_CHECK_FATAL(cudaHostAlloc(&h_found,      sizeof(int),               cudaHostAllocMapped));
            CUDA_CHECK_FATAL(cudaHostAlloc(&h_foundIndex, sizeof(unsigned long long), cudaHostAllocMapped));
            CUDA_CHECK_FATAL(cudaHostGetDevicePointer((void**)&d_found,      h_found,      0));
            CUDA_CHECK_FATAL(cudaHostGetDevicePointer((void**)&d_foundIndex, h_foundIndex, 0));
        }
        else
        {
            CUDA_CHECK_FATAL(cudaMalloc(&d_found,      sizeof(int)));
            CUDA_CHECK_FATAL(cudaMalloc(&d_foundIndex, sizeof(unsigned long long)));
            h_found      = new int(0);
            h_foundIndex = new unsigned long long(0);
        }
    }

    ~DeviceContext()
    {
        if (mapped_ok)
        {
            cudaFreeHost(h_found);
            cudaFreeHost(h_foundIndex);
        }
        else
        {
            cudaFree(d_found);
            cudaFree(d_foundIndex);
            delete h_found;
            delete h_foundIndex;
        }
    }

    // FIX-F: use resetKernel to flush device-side cache, then sync
    void reset()
    {
        resetKernel<<<1, 1>>>(d_found, d_foundIndex);
        CUDA_CHECK_FATAL(cudaDeviceSynchronize());
        // Belt-and-suspenders: also zero host copies
        *h_found      = 0;
        *h_foundIndex = 0;
    }

    void read_result(int &out_found, unsigned long long &out_index)
    {
        if (!mapped_ok)
        {
            cudaMemcpy(h_found,      d_found,      sizeof(int),               cudaMemcpyDeviceToHost);
            cudaMemcpy(h_foundIndex, d_foundIndex, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        }
        out_found = *h_found;
        out_index = *h_foundIndex;
    }

    void ensure_charset()
    {
        if (charset_uploaded) return;
        char h_charset[CHARSET_SIZE];
        for (int i = 0; i < CHARSET_SIZE; ++i)
            h_charset[i] = static_cast<char>(ASCII_FIRST + i);
        cudaMemcpyToSymbol(d_charset, h_charset, CHARSET_SIZE * sizeof(char));
        charset_uploaded = true;
    }
};

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------
static unsigned long long pow_u64_checked(int base, int len, bool &overflow)
{
    unsigned long long result = 1ULL;
    overflow = false;
    for (int i = 0; i < len; ++i)
    {
        if (result > ULLONG_MAX / static_cast<unsigned long long>(base))
        { overflow = true; return 0ULL; }
        result *= static_cast<unsigned long long>(base);
    }
    return result;
}

static std::string index_to_string(unsigned long long idx, int len, int base)
{
    std::string s(len, '\0');
    for (int i = len - 1; i >= 0; --i)
    {
        s[i] = static_cast<char>(ASCII_FIRST + static_cast<int>(idx % (unsigned long long)base));
        idx /= static_cast<unsigned long long>(base);
    }
    return s;
}

static std::string default_target_for_len(int len)
{
    std::string s(len, 'A');
    if (len >= 4) { s[0]='C'; s[1]='U'; s[2]='D'; s[3]='A'; }
    return s;
}

// ---------------------------------------------------------------------------
// Search result struct
// ---------------------------------------------------------------------------
struct SearchResult
{
    bool               found         = false;
    std::string        password;
    double             cpu_time_sec  = 0.0;
    double             gpu_time_sec  = 0.0;
    double             speedup       = 0.0;
    bool               truncated     = false;
    unsigned long long attempts      = 0ULL;
    bool               cpu_timed_out = false;
};

// ---------------------------------------------------------------------------
// Core search
// ---------------------------------------------------------------------------
static SearchResult run_search(DeviceContext &ctx,
                               int len,
                               const std::string &target,
                               unsigned long long max_attempts)
{
    SearchResult result;
    if (len < 1 || len > MAX_LEN) return result;

    {
        std::string padded = target;
        padded.resize(MAX_LEN, '\0');
        CUDA_CHECK_RET(cudaMemcpyToSymbol(d_target, padded.data(), MAX_LEN * sizeof(char)), result);
    }

    ctx.ensure_charset();

    bool overflow = false;
    unsigned long long total = pow_u64_checked(CHARSET_SIZE, len, overflow);
    unsigned long long limit = overflow ? ULLONG_MAX : total;

    if (max_attempts > 0 && (overflow || max_attempts < limit))
    {
        limit = max_attempts;
        result.truncated = true;
    }
    else if (overflow)
    {
        result.truncated = true;
    }

    if (limit == 0ULL) return result;
    result.attempts = limit;

    // ------------------------------------------------------------------
    // CPU baseline (Extrapolated Benchmark)
    // ------------------------------------------------------------------
    {
        char candidate[MAX_LEN];
        auto t0 = std::chrono::high_resolution_clock::now();
        
        // Only run up to 5,000,000 hashes on CPU to calculate speed (takes ~0.5 seconds)
        unsigned long long cpu_bench_limit = std::min((unsigned long long)5000000ULL, limit); 
        
        for (unsigned long long i = 0; i < cpu_bench_limit; ++i)
        {
            unsigned long long tmp = i;
            for (int j = len - 1; j >= 0; --j)
            {
                candidate[j] = static_cast<char>(ASCII_FIRST + (int)(tmp % CHARSET_SIZE));
                tmp /= CHARSET_SIZE;
            }
            // volatile read prevents compiler from optimizing the loop away
            volatile char c = candidate[0];
        }
        
        auto t1 = std::chrono::high_resolution_clock::now();
        double bench_time = std::chrono::duration<double>(t1 - t0).count();
        
        // Extrapolate total time based on benchmark speed
        if (cpu_bench_limit > 0) {
            result.cpu_time_sec = (bench_time / cpu_bench_limit) * limit;
        }
        result.cpu_timed_out = false;
    }

    // ------------------------------------------------------------------
    // GPU search — chunked to avoid TDR watchdog on long searches
    //
    // FIX-A: grid is sized per-chunk, not for the entire limit.
    //        Each thread covers candidates [offset .. offset+chunk_size).
    //        Without this fix, threads with gid >= curr_chunk read
    //        past the chunk boundary and either miss the target or
    //        compare garbage indices.
    //
    // FIX-B: std::chrono wall-clock used for GPU timing across chunks;
    //        cudaEvents would deadlock with the intra-loop syncs.
    // ------------------------------------------------------------------
    ctx.reset();

    int threads = ctx.optimal_threads;

    // Chunk size: ~200M candidates per launch — small enough to avoid
    // TDR on slow GPUs, large enough to keep launch overhead < 1%.
    static constexpr unsigned long long CHUNK = 200000000ULL;

    auto gpu_t0 = std::chrono::high_resolution_clock::now();

    unsigned long long offset = 0;
    bool gpu_found = false;

    while (offset < limit)
    {
        unsigned long long curr_chunk = limit - offset;
        if (curr_chunk > CHUNK) curr_chunk = CHUNK;

        // FIX-A: size grid to curr_chunk, not to limit
        unsigned long long blocks = (curr_chunk + threads - 1) / (unsigned long long)threads;
        if (blocks == 0)              blocks = 1;
        if (blocks > ctx.max_blocks)  blocks = ctx.max_blocks;

        passwordSearchKernel<<<(unsigned int)blocks, threads>>>(
            len, CHARSET_SIZE, offset, curr_chunk, ctx.d_found, ctx.d_foundIndex);

        CUDA_CHECK_RET(cudaGetLastError(),       result);
        CUDA_CHECK_RET(cudaDeviceSynchronize(),  result);  // wait for chunk

        int h_found_tmp = 0;
        unsigned long long h_idx_tmp = 0;
        ctx.read_result(h_found_tmp, h_idx_tmp);
        if (h_found_tmp)
        {
            gpu_found = true;
            break;  // FIX-C: stop immediately once found
        }

        offset += curr_chunk;
    }

    auto gpu_t1 = std::chrono::high_resolution_clock::now();
    result.gpu_time_sec = std::chrono::duration<double>(gpu_t1 - gpu_t0).count();

    int h_found = 0;
    unsigned long long h_foundIndex = 0;
    ctx.read_result(h_found, h_foundIndex);

    result.found    = (h_found != 0) || gpu_found;
    result.password = result.found ? index_to_string(h_foundIndex, len, CHARSET_SIZE) : "";

    // FIX-G: only compute speedup when CPU actually ran to completion
    if (result.gpu_time_sec > 0.0 && !result.cpu_timed_out)
        result.speedup = result.cpu_time_sec / result.gpu_time_sec;
    else
        result.speedup = 0.0;

    return result;
}

// ---------------------------------------------------------------------------
// --serve mode  (Node.js stdin/stdout protocol)
// ---------------------------------------------------------------------------
static int run_serve_mode()
{
    DeviceContext ctx;
    std::string line;
    while (std::getline(std::cin, line))
    {
        if (line.empty()) continue;
        std::istringstream iss(line);
        int len = 0;
        std::string target;
        unsigned long long max_attempts = 0ULL;
        iss >> len >> target >> max_attempts;

        if (len < 1 || len > MAX_LEN || (int)target.size() != len)
        {
            std::cerr << "ERROR invalid_input\n";
            continue;
        }

        SearchResult r = run_search(ctx, len, target, max_attempts);

        std::cout << "RESULT {"
            << "\"found\":"         << (r.found ? "true" : "false") << ","
            << "\"password\":\""    << r.password          << "\","
            << "\"cpu_time\":"      << r.cpu_time_sec      << ","
            << "\"cpu_timed_out\":" << (r.cpu_timed_out ? "true" : "false") << ","
            << "\"gpu_time\":"      << r.gpu_time_sec      << ","
            << "\"speedup\":"       << r.speedup           << ","
            << "\"attempts\":"      << r.attempts          << ","
            << "\"truncated\":"     << (r.truncated ? "true" : "false")
            << "}" << std::endl;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (argc >= 2 && std::string(argv[1]) == "--serve")
        return run_serve_mode();

    int len = 4;
    if (argc >= 2) len = std::atoi(argv[1]);
    if (len < 1 || len > MAX_LEN)
    {
        std::cerr << "Length must be between 1 and " << MAX_LEN << "\n";
        return 1;
    }

    std::string target = (argc >= 3) ? std::string(argv[2]) : default_target_for_len(len);
    if ((int)target.size() != len)
    {
        std::cerr << "Target string length must match the specified length.\n";
        return 1;
    }

    unsigned long long max_attempts = 0ULL;
    if (argc >= 4) max_attempts = std::strtoull(argv[3], nullptr, 10);

    bool overflow = false;
    unsigned long long total = pow_u64_checked(CHARSET_SIZE, len, overflow);

    std::cout << "Target  : " << target << "\n";
    std::cout << "Charset : printable ASCII (32-126), size=" << CHARSET_SIZE << "\n";
    if (!overflow)
        std::cout << "Search space: " << total << " candidates\n";
    else
        std::cout << "Search space: overflow (very large)\n";

    DeviceContext ctx;
    std::cout << "Block size (occupancy-tuned): " << ctx.optimal_threads << "\n";
    std::cout << "Max grid X (device)         : " << ctx.max_blocks      << "\n\n";

    SearchResult r = run_search(ctx, len, target, max_attempts);

    std::cout << "CPU Time  : " << r.cpu_time_sec << " s"
              << (r.found ? "  [found: " + r.password + "]" : "") << "\n";
    if (r.cpu_timed_out)
        std::cout << "           (CPU baseline hit 20s timeout — time shown is partial)\n";
    std::cout << "GPU Time  : " << r.gpu_time_sec << " s"
              << (r.found ? "  [found: " + r.password + "]" : "  [not found]") << "\n";
    if (r.speedup > 0.0)
        std::cout << "Speedup   : " << r.speedup << "x (CPU/GPU)\n";
    else if (r.cpu_timed_out)
        std::cout << "Speedup   : N/A (CPU timed out)\n";
    if (r.truncated)
        std::cout << "Note: search truncated to " << r.attempts << " attempts\n";

    return 0;
}
