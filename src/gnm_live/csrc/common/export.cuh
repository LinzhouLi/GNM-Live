#pragma once
#ifdef _WIN32
#define GNM_EXPORT extern "C" __declspec(dllexport)
#else
#define GNM_EXPORT extern "C" __attribute__((visibility("default")))
#endif
