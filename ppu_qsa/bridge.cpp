#include <ATen/cuda/CUDAContextLight.h>
#include "bridge.hpp"
QsaDeviceProperties const* qsaTorchDeviceProperties() {
    auto const* d = at::cuda::getCurrentDeviceProperties();
    static thread_local QsaDeviceProperties p;
    p = {d->major, d->minor, d->multiProcessorCount, d->name};
    return &p;
}
#include <ATen/cuda/CUDAGraphsUtils.cuh>
bool qsaTorchCaptureActive() {
    return at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None;
}
