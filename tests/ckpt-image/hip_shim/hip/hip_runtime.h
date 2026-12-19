// CPU stand-in for the few HIP calls CheckpointStore makes, so g9-ckpt-image-test runs the real store on a machine
// without a GPU ("device" and pinned host memory are both malloc; copies are synchronous memcpy).
#pragma once
#include <cstdlib>
#include <cstring>
#include <cstddef>
typedef int hipError_t;
typedef void * hipStream_t;
enum { hipSuccess = 0, hipErrorOutOfMemory = 2 };
typedef enum { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost, hipMemcpyDeviceToDevice, hipMemcpyDefault } hipMemcpyKind;
inline const char * hipGetErrorString(hipError_t) { return "shim error"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipMalloc(void ** p, size_t n) { *p = malloc(n); return *p ? hipSuccess : hipErrorOutOfMemory; }
inline hipError_t hipFree(void * p) { free(p); return hipSuccess; }
inline int g_shim_host_allocs = 0, g_shim_host_frees = 0, g_shim_host_fail = 0;   // calls; fail: refuse that many next pins
inline hipError_t hipHostMalloc(void ** p, size_t n, unsigned = 0) {
    if (g_shim_host_fail > 0) { --g_shim_host_fail; *p = nullptr; return hipErrorOutOfMemory; }
    ++g_shim_host_allocs; *p = malloc(n); return *p ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipHostFree(void * p) { ++g_shim_host_frees; free(p); return hipSuccess; }
inline hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind, hipStream_t = nullptr) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipMemcpy(void * d, const void * s, size_t n, hipMemcpyKind) { memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
