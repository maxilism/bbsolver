// Optional CUDA worker for binary blank-tape batches. Host tests exercise
// the same table encoding and tape arithmetic without a CUDA installation.
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <mutex>
#define BOTH __host__ __device__
#ifdef _WIN32
#define BB_API extern "C" __declspec(dllexport)
#else
#define BB_API extern "C"
#endif
#else
#define BOTH
#endif

struct Obs { int32_t status, steps, state, head, ones, nonblank; };

namespace {
constexpr int max_count = 65536, max_steps = 1000000;
struct alignas(16) Table { uint64_t next; uint32_t action, pad; };
static_assert(sizeof(Obs) == 24 && sizeof(Table) == 16);
enum { LIMIT, HALT, UNDEFINED, NORMALIZED, RETRY };
enum { EXPLICIT = 8, MISSING = 9, INSERTED = 10 };

// Cell zero lies near the middle of a word. The tape includes the final
// probe at either extreme. Interleave consecutive lanes at each word.
constexpr int origin(int span) { return ((span + 15) / 32) * 32 + 16; }
constexpr int words(int span) { return (origin(span) + span) / 32 + 1; }
constexpr int stride(int n) { return (n + 31) & ~31; }
constexpr int capacity = max_count * words(4096);
constexpr int lanes(int span) { return (capacity / words(span)) & ~31; }
static_assert(words(4096) == 257 && lanes(max_steps) >= 256);

bool pack(const int16_t *src, int len, int n, int limit, int normalize, Table *out) {
    if (!src || n < 1 || n > max_count || len < n*8 || len > n*50 ||
        limit < 0 || limit > max_steps || (normalize != 0 && normalize != 1))
        return false;
    for (int i = 0; i < n; ++i) {
        if (len < 2) return false;
        int states = src[0];
        if (states < 1 || states > 8 || src[1] != 2 || len < 2 + 6*states)
            return false;
        len -= 2 + 6*states;
        src += 2;
        Table t{};
        for (int j = 0; j < 2*states; ++j, src += 3) {
            int w = src[0], d = src[1], q = src[2];
            if (unsigned(w) > 1 || (d != -1 && d != 1) || q < -2 || q >= states)
                return false;
            int dest = q < 0 ? 7-q : q;
            int action = w + (d + 1);
            if (normalize && q == -2) { dest = INSERTED; action = 3; }
            t.next |= uint64_t(dest) << (4*j);
            t.action |= uint32_t(action) << (2*j);
        }
        out[i] = t;
    }
    return len == 0;
}

// A monotone traversal of an entire fresh word has taken 32 zero-input
// transitions in one direction. With at most eight states, q is already
// on a cycle and stays on untouched cells for the rest of the budget.
BOTH Obs drift(Table t, int q, int h, int ones, int direction, int n, int limit) {
    int start = q, length = 0, marks = 0;
    do {
        marks += (t.action >> (4*q)) & 1;
        q = int((t.next >> (8*q)) & 15);
        ++length;
    } while (q != start);
    int left = limit - n;
    ones += marks * (left / length);
    for (int i = left % length; i; --i) {
        ones += (t.action >> (4*q)) & 1;
        q = int((t.next >> (8*q)) & 15);
    }
    return {LIMIT, limit, q, h + left*direction, ones, ones};
}

BOTH Obs simulate(Table t, uint32_t *tape, int pitch, int limit, int zero, int size) {
    int q = 0, h = 0, ones = 0, block = zero / 32;
    int low = block, high = block, fresh = -32;
    uint32_t word = 0;
    for (int n = 0; ; ++n) {
        int x = h + zero;
        if (int(unsigned(x) >> 5) != block) {
            if (unsigned(x) >= unsigned(size * 32))
                return {RETRY, 0, 0, 0, 0, 0};
            tape[block * pitch] = word;
            block = x / 32;
            // The head moves by one cell. Every word in [low, high] other
            // than the current one has been stored on this run.
            if (block < low || block > high) {
                if (n - fresh == 32)
                    return drift(t, q, h, ones, block < low ? -1 : 1, n, limit);
                if (block < low) low = block;
                else high = block;
                fresh = n;
                word = 0;
            } else {
                fresh = -32;
                word = tape[block * pitch];
            }
        }
        int bit = x & 31;
        int read = (word >> bit) & 1;
        int slot = q * 2 + read;
        int next = int((t.next >> (slot * 4)) & 15);
        if (next == MISSING || n == limit)
            return {next == MISSING ? UNDEFINED : LIMIT, n, q, h, ones, ones};
        int action = (t.action >> (slot * 2)) & 3;
        ones += (action & 1) - read;
        word ^= uint32_t((action & 1) ^ read) << bit;
        h += (action & 2) - 1;
        if (next >= EXPLICIT)
            return {next == EXPLICIT ? HALT : NORMALIZED, n+1, -1, h, ones, ones};
        q = next;
    }
}

#ifdef __CUDACC__
constexpr int threads = 128;
struct Buffers {
    Table tables[max_count];
    Obs results[max_count];
    uint8_t keep[max_count];
    int overflow[max_count+1];
    uint32_t tape[capacity];
};

__global__ void run(Buffers *data, int count, int pitch, int limit, int zero, int size,
                    const int *indices, bool filter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = indices ? indices[i] : i;
    Obs o = simulate(data->tables[row], data->tape+i, pitch, limit, zero, size);
    if (o.status == RETRY) {
        int index = atomicAdd(data->overflow, 1);
        data->overflow[1+index] = row;
    } else if (filter) {
        data->keep[row] = o.status == LIMIT;
    } else {
        data->results[row] = o;
    }
}

__global__ void probe() {}

std::mutex guard;
Table host[max_count];
thread_local const char *message = "no calls yet";
thread_local char device_name[256]{};

// Buffer addresses belong to a single device for the process lifetime.
// Serialize access, and use our own stream so callers need not synchronize
// their unrelated GPU work with each batch.
struct Workspace {
    Buffers *data = nullptr;
    cudaStream_t stream = nullptr;
    int device = -1;
    cudaDeviceProp info{};

    cudaError_t prepare() {
        int id = -1;
        auto code = cudaGetDevice(&id);
        if (code != cudaSuccess) return code;
        if (device != -1) return device == id ? cudaSuccess : cudaErrorInvalidDevice;
        code = cudaGetDeviceProperties(&info, id);
        if (code != cudaSuccess) return code;
        code = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (code != cudaSuccess) return code;
        probe<<<1, 1, 0, stream>>>();
        code = cudaGetLastError();
        if (code == cudaSuccess) code = cudaStreamSynchronize(stream);
        if (code == cudaSuccess) code = cudaMalloc(&data, sizeof(Buffers));
        if (code != cudaSuccess) {
            cudaStreamDestroy(stream);
            stream = nullptr;
            return code;
        }
        device = id;
        return cudaSuccess;
    }

    cudaError_t launch(int n, int limit, int span, const int *indices, bool filter) {
        run<<<(n + threads - 1)/threads, threads, 0, stream>>>(
            data, n, stride(n), limit, origin(span), words(span), indices, filter);
        return cudaGetLastError();
    }

    cudaError_t execute(int n, int limit, Obs *out, uint8_t *keep) {
        auto code = cudaMemcpyAsync(data->tables, host, n*sizeof(Table), cudaMemcpyHostToDevice, stream);
        if (code != cudaSuccess) return code;
        if (n <= lanes(limit)) {
            code = launch(n, limit, limit, nullptr, keep != nullptr);
            if (code != cudaSuccess) return code;
        } else {
            // Most long runs touch only a fraction of the reachable tape.
            // Retry just the outliers with space for their full budgets.
            code = cudaMemsetAsync(data->overflow, 0, sizeof(int), stream);
            if (code != cudaSuccess) return code;
            code = launch(n, limit, 4096, nullptr, keep != nullptr);
            if (code != cudaSuccess) return code;
            int retry = 0;
            code = cudaMemcpyAsync(&retry, data->overflow, sizeof(int), cudaMemcpyDeviceToHost, stream);
            if (code != cudaSuccess) return code;
            code = cudaStreamSynchronize(stream);
            if (code != cudaSuccess) return code;
            for (int i = 0; i < retry; i += lanes(limit)) {
                int count = retry - i < lanes(limit) ? retry - i : lanes(limit);
                code = launch(count, limit, limit, data->overflow + i + 1, keep != nullptr);
                if (code != cudaSuccess) return code;
            }
        }
        if (keep)
            return cudaMemcpyAsync(keep, data->keep, n, cudaMemcpyDeviceToHost, stream);
        return cudaMemcpyAsync(out, data->results, n*sizeof(Obs), cudaMemcpyDeviceToHost, stream);
    }
} workspace;

int status(cudaError_t code) {
    if (code == cudaSuccess) {
        std::memcpy(device_name, workspace.info.name, sizeof(device_name));
        device_name[sizeof(device_name)-1] = '\0';
        message = "ok";
        return 0;
    }
    message = cudaGetErrorString(code);
    return code == cudaErrorMemoryAllocation ? 2 : 3;
}
#endif
} // namespace

#ifdef __CUDACC__
BB_API const char *bb_cuda_error() { return message; }
BB_API const char *bb_cuda_device() { return device_name; }

BB_API int32_t bb_cuda_probe() {
    std::lock_guard<std::mutex> lock(guard);
    return status(workspace.prepare());
}

static int32_t batch(const int16_t *src, int32_t len, int32_t count, int32_t limit,
                     int32_t normalize, Obs *out, uint8_t *keep) {
    std::lock_guard<std::mutex> lock(guard);
    if ((!out && !keep) || !pack(src, len, count, limit, normalize, host)) {
        message = "expected 1..65536 binary tables, 1..8 states, 0..1000000 steps, policy 0 or 1";
        return 1;
    }
    auto code = workspace.prepare();
    if (code != cudaSuccess) return status(code);
    code = workspace.execute(count, limit, out, keep);
    // Wait before host buffers can be reused, including on launch failure.
    auto finished = cudaStreamSynchronize(workspace.stream);
    return status(code == cudaSuccess ? finished : code);
}

BB_API int32_t bb_run_batch(const int16_t *src, int32_t len, int32_t count,
                            int32_t limit, int32_t normalize, Obs *out) {
    return batch(src, len, count, limit, normalize, out, nullptr);
}

BB_API int32_t bb_filter_batch(const int16_t *src, int32_t len, int32_t count,
                               int32_t limit, int32_t normalize, uint8_t *keep) {
    return batch(src, len, count, limit, normalize, nullptr, keep);
}
#endif
