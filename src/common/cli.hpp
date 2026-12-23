#pragma once

#include <charconv>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>

// Returns the positive integer written in text. Throws std::invalid_argument if
// text contains anything else or if the number does not fit in an int.
inline int parse_positive(const std::string &text) {
    int value = 0;
    const char* end = text.data() + text.size();
    const std::from_chars_result result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc() || result.ptr != end || value < 1) {
        throw std::invalid_argument("'" + text + "' is not a positive integer");
    }
    return value;
}

// The options of a program, written on the command line as --name value.
class Options {
  public:
    // Reads the arguments of main. defaults gives the name, without "--", and
    // the default value of each option that the program accepts. Throws
    // std::invalid_argument for an unknown or repeated option and for one
    // without a value, so that a typo cannot silently change a measurement.
    Options(const int argc, const char* const* argv,
            const std::map<std::string, std::string> &defaults)
        : values(defaults) {
        std::set<std::string> given;
        for (int i = 1; i < argc; i += 2) {
            const std::string option = argv[i];
            if (option.rfind("--", 0) != 0 || values.count(option.substr(2)) == 0) {
                throw std::invalid_argument("unknown option '" + option + "'");
            }
            const std::string value = i + 1 < argc ? argv[i + 1] : "";
            if (value.empty() || value.rfind("--", 0) == 0) {
                throw std::invalid_argument("missing value for '" + option + "'");
            }
            if (!given.insert(option).second) {
                throw std::invalid_argument("'" + option + "' is given twice");
            }
            values[option.substr(2)] = value;
        }
    }

    // Returns the value of an option. Throws std::out_of_range if the name is
    // not among the defaults, which is a mistake in the program.
    std::string text(const std::string &name) const { return values.at(name); }

    // Returns the value of an option that must be a positive integer.
    int integer(const std::string &name) const { return parse_positive(text(name)); }

  private:
    std::map<std::string, std::string> values;
};
