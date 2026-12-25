#pragma once
// qtgmc_platform: the OS abstraction layer of qtgmc-hip.
//
// All OS-specific headers (<windows.h>, <io.h>, <fcntl.h>, <dlfcn.h>, <unistd.h>) are confined to
// src/qtgmc_platform.cpp; this header only uses the standard library, so it is safe to include
// from any TU (including the GPU kernels' host side) without leaking min/max macros etc.
//
// Path convention: every std::string path handed across a module boundary (VapourSynth's
// getPluginPath / WeightsPath, the CLI argv, QTGMCParams::nnedi3_weights_path) is UTF-8.
// Convert to std::filesystem::path only via utf8_to_path() and back only via path_to_utf8():
// on Windows, the narrow fs::path constructor / path::string() use the ANSI code page (and
// path::string() can throw for unrepresentable characters). On POSIX both are identity-like.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qtgmc {

// UTF-8 bytes -> filesystem path (Windows: MultiByteToWideChar(CP_UTF8) into a wide path; POSIX:
// via std::u8string, C++20). Empty input -> empty path. Never throws for encoding reasons.
std::filesystem::path utf8_to_path(std::string_view s);

// Filesystem path -> UTF-8 bytes (via path::u8string()). Never throws ACP encoding errors.
std::string path_to_utf8(const std::filesystem::path& p);

// Value of the environment variable `ascii_name` as a path (Windows: GetEnvironmentVariableW, so
// non-ASCII values survive; POSIX: std::getenv). std::nullopt if unset or empty.
std::optional<std::filesystem::path> getenv_path(const char* ascii_name);

// Full path of the running executable (Windows: GetModuleFileNameW(nullptr); Linux:
// /proc/self/exe). Empty path if unknown (other platforms, or on failure).
std::filesystem::path executable_path();

// Full path of the module (DLL / shared object / executable) that contains `addr`
// (Windows: GetModuleHandleExW(FROM_ADDRESS | UNCHANGED_REFCOUNT) + GetModuleFileNameW;
// POSIX: dladdr). Empty path on failure.
std::filesystem::path module_path_of(const void* addr);

// Pin the module that contains `addr` for the lifetime of the process, so FreeLibrary never
// unloads it (and never tears down the GPU runtimes it carries mid-process). Windows:
// GetModuleHandleExW(FROM_ADDRESS | PIN), the exact counterpart of the Linux `-z nodelete`
// link flag; POSIX: no-op (the plugin is linked with -z nodelete instead).
void pin_module_of(const void* addr);

// Platform-specific system directories searched for nnedi3_weights.bin, in priority order:
//   Linux/POSIX: /usr/share/qtgmc-hip, /usr/local/share/qtgmc-hip, /usr/lib/vapoursynth,
//                /usr/lib/x86_64-linux-gnu/vapoursynth
//   Windows    : %APPDATA%\VapourSynth\plugins64, %APPDATA%\VapourSynth\plugins64\qtgmc_hip,
//                %ProgramFiles%\VapourSynth\plugins (entries with an unset variable are skipped)
std::vector<std::filesystem::path> platform_weights_dirs();

// std::fopen with a UTF-8 path (Windows: _wfopen on the UTF-16 conversion of path and mode).
std::FILE* fopen_utf8(const std::string& path, const char* mode);

// Absolute fseek with a 64-bit offset (fseek takes a long, 32 bits on Windows). false on failure.
bool seek64(std::FILE* fp, int64_t offset);

// Switch a stdio stream (stdin / stdout) to binary mode: no CRLF translation, no 0x1A EOF.
// Windows: _setmode(_fileno(fp), _O_BINARY); POSIX: no-op.
void set_binary_mode(std::FILE* fp);

#ifdef _WIN32
// UTF-16 (wmain argv, Win32 W APIs) -> UTF-8. Invalid UTF-16 is replaced by U+FFFD.
std::string wide_to_utf8(const wchar_t* s);
#endif

} // namespace qtgmc
