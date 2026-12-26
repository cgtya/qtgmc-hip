// qtgmc_platform.cpp: the ONLY translation unit that includes OS headers (<windows.h>, <io.h>,
// <fcntl.h>, <dlfcn.h>, <unistd.h>). See include/qtgmc_platform.hpp for the contract.
#include "qtgmc_platform.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <memory>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#else
#  include <dlfcn.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace qtgmc {

namespace fs = std::filesystem;

namespace {

// Absolute and normalized, with every existing directory and link resolved; the file itself may be missing
fs::path resolved_name(fs::path p) {
    std::error_code ec;
    if (const fs::path a = fs::absolute(p, ec); !ec) p = a;
    for (int i = 0; i < 40 && fs::is_symlink(fs::symlink_status(p, ec)); ++i) {   // also a link to a missing file
        const fs::path to = fs::read_symlink(p, ec);
        if (ec) break;
        p = p.parent_path() / to;   // an absolute target replaces the whole path
    }
    const fs::path c = fs::weakly_canonical(p, ec);
    return (ec ? p : c).lexically_normal();
}

FileRead read_stream(std::FILE* fp, size_t max_bytes, std::string& data, std::string& why) {
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> close(fp, &std::fclose);
    char buf[16384];
    while (data.size() < max_bytes) {
        const size_t n = std::fread(buf, 1, std::min(sizeof(buf), max_bytes - data.size()), fp);
        data.append(buf, n);
        if (n == 0) break;
    }
    if (!std::ferror(fp)) return FileRead::Ok;
    why = std::generic_category().message(errno);
    return FileRead::Failed;
}

} // namespace

#ifdef _WIN32
// ============================================================================
// Windows
// ============================================================================
namespace {

// UTF-8 -> UTF-16. Invalid sequences become U+FFFD (no MB_ERR_INVALID_CHARS): never throws for
// encoding reasons, unlike the MSVC STL's fs::path(std::u8string) which rejects invalid UTF-8.
std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    if (s.size() > static_cast<size_t>(INT_MAX)) return {};
    const int len = static_cast<int>(s.size());
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), len, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, s.data(), len, w.data(), n) != n) return {};
    return w;
}

// UTF-16 -> UTF-8. Unpaired surrogates (legal in NTFS names) become U+FFFD (no
// WC_ERR_INVALID_CHARS): never throws, unlike path::u8string() on MSVC.
std::string wide_to_utf8_n(const wchar_t* s, size_t count) {
    if (!s || count == 0) return {};
    if (count > static_cast<size_t>(INT_MAX)) return {};
    const int len = static_cast<int>(count);
    const int n = WideCharToMultiByte(CP_UTF8, 0, s, len, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string u(static_cast<size_t>(n), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, s, len, u.data(), n, nullptr, nullptr) != n) return {};
    return u;
}

// GetModuleFileNameW in a growing-buffer loop (long paths beyond MAX_PATH). h == nullptr -> the
// process executable. Returns an empty string on failure.
std::wstring module_file_name(HMODULE h) {
    constexpr size_t kMaxChars = 32768 * 4;                       // > UNICODE_STRING max (32767)
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD cap = static_cast<DWORD>(buf.size());
        const DWORD n = GetModuleFileNameW(h, buf.data(), cap);
        if (n == 0) return {};
        if (n < cap) {                                            // fits (n excludes the NUL)
            buf.resize(n);
            return buf;
        }
        // n == cap: truncated (ERROR_INSUFFICIENT_BUFFER) -> grow and retry
        if (buf.size() >= kMaxChars) return {};
        buf.resize(buf.size() * 2);
    }
}

} // namespace

std::string wide_to_utf8(const wchar_t* s) {
    return s ? wide_to_utf8_n(s, std::wcslen(s)) : std::string();
}

fs::path utf8_to_path(std::string_view s) {
    return fs::path(utf8_to_wide(s));
}

std::string path_to_utf8(const fs::path& p) {
    const std::wstring w = p.wstring();                         // value_type is wchar_t: no conversion
    return wide_to_utf8_n(w.c_str(), w.size());
}

std::optional<fs::path> getenv_path(const char* ascii_name) {
    if (!ascii_name || !*ascii_name) return std::nullopt;
    const std::wstring name(ascii_name, ascii_name + std::strlen(ascii_name));   // ASCII names only
    std::wstring value;
    DWORD need = GetEnvironmentVariableW(name.c_str(), nullptr, 0);   // size incl. NUL, 0 if unset
    for (int attempt = 0; attempt < 4 && need > 0; ++attempt) {
        value.assign(need, L'\0');
        const DWORD n = GetEnvironmentVariableW(name.c_str(), value.data(), need);
        if (n == 0) return std::nullopt;                           // unset (or empty) meanwhile
        if (n < need) {                                            // success: n excludes the NUL
            value.resize(n);
            return fs::path(value);
        }
        need = n;                                                  // grew concurrently: retry
    }
    return std::nullopt;
}

fs::path executable_path() {
    return fs::path(module_file_name(nullptr));
}

fs::path module_path_of(const void* addr) {
    HMODULE h = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCWSTR>(addr), &h) || !h) {
        return {};
    }
    return fs::path(module_file_name(h));
}

void pin_module_of(const void* addr) {
    // Counterpart of the Linux `-z nodelete`: once pinned, FreeLibrary (VapourSynth core teardown)
    // never unloads the DLL, so cudart/HIP fat-binary unregistration never runs under the loader
    // lock in DLL_PROCESS_DETACH mid-process.
    HMODULE h = nullptr;
    (void)GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                             static_cast<LPCWSTR>(addr), &h);
}

std::vector<fs::path> platform_weights_dirs() {
    // Environment variables instead of SHGetKnownFolderPath: no shell32/ole32 link dependency.
    std::vector<fs::path> dirs;
    if (const auto appdata = getenv_path("APPDATA")) {
        const fs::path plugins64 = *appdata / L"VapourSynth" / L"plugins64";
        dirs.push_back(plugins64);
        dirs.push_back(plugins64 / L"qtgmc_hip");
    }
    if (const auto progfiles = getenv_path("ProgramFiles")) {
        dirs.push_back(*progfiles / L"VapourSynth" / L"plugins");
    }
    return dirs;
}

std::FILE* fopen_utf8(const std::string& path, const char* mode) {
    if (!mode) return nullptr;
    const std::wstring wpath = utf8_to_wide(path);
    const std::wstring wmode = utf8_to_wide(mode);
    if (wpath.empty() || wmode.empty()) return nullptr;
    return _wfopen(wpath.c_str(), wmode.c_str());
}

FileRead read_file_shared(const std::string& path, size_t max_bytes, std::string& data, std::string& why) {
    data.clear();
    const std::wstring name = utf8_to_wide(path);
    HANDLE h = INVALID_HANDLE_VALUE;
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 10; ++attempt) {   // the file may be locked for the moment in which it is replaced
        if (attempt > 0) Sleep(10);
        h = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        err = h == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_DELETE_PENDING) break;
    }
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) return FileRead::Missing;
    if (err != ERROR_SUCCESS) {
        why = std::system_category().message(static_cast<int>(err));
        return FileRead::Failed;
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) {
        CloseHandle(h);
        why = "no free file descriptor";
        return FileRead::Failed;
    }
    std::FILE* fp = _fdopen(fd, "rb");   // owns fd, which owns h
    if (!fp) {
        _close(fd);
        why = "no free file stream";
        return FileRead::Failed;
    }
    return read_stream(fp, max_bytes, data, why);
}

std::error_code replace_file(const std::string& from, const std::string& to) {
    const std::wstring a = utf8_to_wide(from), b = utf8_to_wide(to);
    DWORD err = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 20; ++attempt) {   // up to half a second: readers hold the file only briefly
        if (attempt > 0) Sleep(25);
        if (MoveFileExW(a.c_str(), b.c_str(), MOVEFILE_REPLACE_EXISTING)) return {};
        err = GetLastError();
        // An open target gives either of these, depending on the file system and on how it was opened
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
    }
    return {static_cast<int>(err), std::system_category()};
}

bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec) && !ec) return true;
    const std::wstring x = resolved_name(a).wstring(), y = resolved_name(b).wstring();
    return CompareStringOrdinal(x.c_str(), static_cast<int>(x.size()), y.c_str(), static_cast<int>(y.size()), TRUE) == CSTR_EQUAL;
}

bool seek64(std::FILE* fp, int64_t offset) {
    return fp && _fseeki64(fp, offset, SEEK_SET) == 0;
}

void set_binary_mode(std::FILE* fp) {
    if (!fp) return;
    const int fd = _fileno(fp);
    if (fd >= 0) (void)_setmode(fd, _O_BINARY);
}

#else
// ============================================================================
// POSIX
// ============================================================================
fs::path utf8_to_path(std::string_view s) {
    if (s.empty()) return {};   // a default-constructed string_view has data() == nullptr
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

std::optional<fs::path> getenv_path(const char* ascii_name) {
    if (!ascii_name || !*ascii_name) return std::nullopt;
    const char* v = std::getenv(ascii_name);
    if (!v || v[0] == '\0') return std::nullopt;
    return fs::path(v);
}

fs::path executable_path() {
#if defined(__linux__)
    std::string buf(4096, '\0');
    for (int attempt = 0; attempt < 6; ++attempt) {               // up to 128 KiB
        const ssize_t len = readlink("/proc/self/exe", buf.data(), buf.size());
        if (len <= 0) return {};
        if (static_cast<size_t>(len) < buf.size()) {               // not truncated
            buf.resize(static_cast<size_t>(len));
            return fs::path(buf);
        }
        buf.resize(buf.size() * 2);
    }
    return {};
#else
    return {};
#endif
}

fs::path module_path_of(const void* addr) {
    Dl_info info{};
    if (addr && dladdr(addr, &info) != 0 && info.dli_fname && info.dli_fname[0] != '\0') {
        return fs::path(info.dli_fname);
    }
    return {};
}

void pin_module_of(const void* /*addr*/) {
    // No-op: the POSIX plugin is linked with -z nodelete (CMakeLists.txt).
}

std::vector<fs::path> platform_weights_dirs() {
    return {
        fs::path("/usr/share/qtgmc-hip"),
        fs::path("/usr/local/share/qtgmc-hip"),
        fs::path("/usr/lib/vapoursynth"),
        fs::path("/usr/lib/x86_64-linux-gnu/vapoursynth"),
    };
}

std::FILE* fopen_utf8(const std::string& path, const char* mode) {
    return std::fopen(path.c_str(), mode);
}

FileRead read_file_shared(const std::string& path, size_t max_bytes, std::string& data, std::string& why) {
    data.clear();
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp) return read_stream(fp, max_bytes, data, why);
    if (errno == ENOENT) return FileRead::Missing;
    why = std::generic_category().message(errno);
    return FileRead::Failed;
}

std::error_code replace_file(const std::string& from, const std::string& to) {
    std::error_code ec;
    fs::rename(utf8_to_path(from), utf8_to_path(to), ec);
    return ec;
}

bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return (fs::equivalent(a, b, ec) && !ec) || resolved_name(a) == resolved_name(b);
}

bool seek64(std::FILE* fp, int64_t offset) {
    static_assert(sizeof(off_t) >= sizeof(int64_t));
    return fp && fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
}

void set_binary_mode(std::FILE* /*fp*/) {
    // No-op: POSIX stdio has no text mode.
}
#endif

} // namespace qtgmc
