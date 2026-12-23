#include <string>

#include "check.hpp"
#include "common/build_info.hpp"

// Compares the names written by CMake with the macros set by the compiler.
int main() {
    const std::string build = BUILD_NAME;
    const std::string compiler = COMPILER_NAME;

#if PP_VECTORIZE
    const std::string mode = "vec";
#else
    const std::string mode = "novec";
#endif
    // The name of a sanitizer build continues after the mode, e.g. vec-thread.
    CHECK(build == mode || build.rfind(mode + "-", 0) == 0);
    // A Debug build must not look like a measurement build. Of the build types,
    // only Debug does not define NDEBUG.
    const bool marked_debug = build.find("-debug") != std::string::npos;
#ifdef NDEBUG
    CHECK(!marked_debug);
#else
    CHECK(marked_debug);
#endif

    // clang++ also defines __GNUC__, so __clang__ is tested first.
#ifdef __clang__
    const std::string expected = "Clang " + std::to_string(__clang_major__) + "." +
                                 std::to_string(__clang_minor__) + "." +
                                 std::to_string(__clang_patchlevel__);
#else
    const std::string expected = "GNU " + std::to_string(__GNUC__) + "." +
                                 std::to_string(__GNUC_MINOR__) + "." +
                                 std::to_string(__GNUC_PATCHLEVEL__);
#endif
    CHECK(compiler == expected);

    return check_status();
}
