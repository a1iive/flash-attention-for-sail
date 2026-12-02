#pragma once
struct QsaDeviceProperties { int major, minor, multiProcessorCount; const char* name; };
QsaDeviceProperties const* qsaTorchDeviceProperties();
bool qsaTorchCaptureActive();
